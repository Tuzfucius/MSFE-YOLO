"""
Weight migration: yolov8n.pt → MSFE-YOLO variants.

Maps C2f pretrained weights onto SCF dual Bottleneck chains so that
structurally compatible parameters are not randomly initialized.

Usage:
    python migrate_weights.py yolov8n-scf.yaml
    python migrate_weights.py yolov8n-msfe.yaml
    python migrate_weights.py yolov8n-scf-ff.yaml

Output:  <yaml_stem>-migrated.pt  (e.g. yolov8n-scf-migrated.pt)

Does NOT modify ultralytics source code.
"""

import re
import sys
import math
from pathlib import Path

import torch
import torch.nn as nn


# ── helpers ──────────────────────────────────────────────────────────
def _kaiming_tensor(shape, fan_in, scale=1.0):
    """Kaiming-normal tensor scaled for mild initialization."""
    t = torch.empty(shape)
    nn.init.kaiming_normal_(t, mode="fan_in", nonlinearity="relu")
    t *= scale
    return t


def _build_model(yaml_path):
    """Build a raw nn.Module from a YOLO model YAML (no Detect head needed)."""
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel(str(yaml_path), ch=3, nc=80, verbose=False)
    return model


def _load_pretrained(weights_path="yolov8n.pt"):
    """Load pretrained checkpoint state_dict."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if "model" in ckpt:
        sd = ckpt["model"].state_dict()
    else:
        sd = ckpt
    # Normalise key prefixes (some checkpoints use 'model.model.…')
    clean = {}
    for k, v in sd.items():
        clean[k] = v
    return clean


# ── SCF cv2 weight migration ─────────────────────────────────────────
def _migrate_cv2_weight(old_w, new_w):
    """Copy matched input channels; new channels keep Kaiming init.

    old_w: (c_out, (2+n)*c_inner, 1, 1)   — C2f cv2 weight
    new_w: (c_out, (2+2n)*c_inner, 1, 1)  — SCF cv2 weight
    """
    old_ch = old_w.shape[1]
    new_w[:, :old_ch, :, :] = old_w
    # New channels (old_ch:) already Kaiming-initialised → keep them
    return new_w


# ── EMA gentle re-init ───────────────────────────────────────────────
# EMA has NO counterpart in C2f — we soften the default Kaiming so
# sigmoid gates start near 0.5 (≈ identity / bypass).
def _reinit_ema(msfe_sd):
    """Re-initialise EMA layers with Kaiming × 0.1."""
    ema_conv_keys = [(k, v) for k, v in msfe_sd.items()
                     if re.search(r"\.(conv1x1|conv3x3)\.weight$", k)]
    for k, v in ema_conv_keys:
        fan_in = v.shape[1] * v.shape[2] * v.shape[3]  # C_in × kH × kW
        with torch.no_grad():
            v.copy_(_kaiming_tensor(v.shape, fan_in, scale=0.1))
    # GN weights/biases already have reasonable defaults — keep them.


# ── main migration ───────────────────────────────────────────────────
def migrate(yaml_path: str, pretrained_path: str = "yolov8n.pt",
            output_dir: str = "."):
    """Main entry: build model, load weights, apply mappings, save."""

    yaml_path = Path(yaml_path)
    pretrained_path = Path(pretrained_path)
    output_dir = Path(output_dir)

    # 1. Build models ---------------------------------------------------
    print(f"Building MSFE model from {yaml_path.name} …")
    msfe = _build_model(yaml_path)
    msfe_sd = msfe.state_dict()

    print(f"Loading pretrained weights from {pretrained_path.name} …")
    pretrained_sd = _load_pretrained(pretrained_path)

    # 2. Standard intersect (key + shape match) -------------------------
    matched_standard = {}
    for k, v in pretrained_sd.items():
        if k in msfe_sd and v.shape == msfe_sd[k].shape:
            matched_standard[k] = v
            msfe_sd[k] = v  # safe copy

    # 3. Manual migrations ----------------------------------------------
    migrated_bottleneck = 0
    migrated_cv2 = 0

    # Regex to decompose C2f sub-keys
    c2f_m_re = re.compile(r"^(model\.\d+)\.m\.(\d+)\.(.+)")
    c2f_cv2_re = re.compile(r"^(model\.\d+)\.cv2\.conv\.weight$")

    for old_k, old_v in pretrained_sd.items():
        # --- 3a. C2f m.<j>.* → SCF m1.<j>.* AND m2.<j>.* ---------------
        m = c2f_m_re.match(old_k)
        if m:
            prefix, b_idx, rest = m.groups()
            for chain in ("m1", "m2"):
                new_k = f"{prefix}.{chain}.{b_idx}.{rest}"
                if new_k in msfe_sd and old_v.shape == msfe_sd[new_k].shape:
                    msfe_sd[new_k] = old_v.clone()
                    migrated_bottleneck += 1
            continue

        # --- 3b. C2f cv2.weight → SCF cv2.weight (partial copy) --------
        m2 = c2f_cv2_re.match(old_k)
        if m2 and old_k in msfe_sd:
            if old_v.shape != msfe_sd[old_k].shape:
                _migrate_cv2_weight(old_v.clone(), msfe_sd[old_k])
                migrated_cv2 += 1
            continue

    # 4. EMA gentle re-init ---------------------------------------------
    _reinit_ema(msfe_sd)

    # 5. Stats ----------------------------------------------------------
    # Count migrated keys (different name, same value as pretrained)
    total_new = len(msfe_sd)
    c2f_m_re2 = re.compile(r"^(model\.\d+)\.m\.(\d+)\.(.+)")

    migrated_keys = 0
    for old_k, old_v in pretrained_sd.items():
        m = c2f_m_re2.match(old_k)
        if m:
            prefix, b_idx, rest = m.groups()
            for chain in ("m1", "m2"):
                new_k = f"{prefix}.{chain}.{b_idx}.{rest}"
                if new_k in msfe_sd and old_v.shape == msfe_sd[new_k].shape:
                    if torch.equal(old_v, msfe_sd[new_k]):
                        migrated_keys += 1

    effective = len(matched_standard) + migrated_keys
    still_random = total_new - effective

    print(
        f"\n  {'Standard (shape match)':<30s} {len(matched_standard):>5d}"
        f"\n  {'Bottleneck m→m1+m2':<30s} {migrated_bottleneck:>5d} keys"
        f"\n  {'cv2 partial copy':<30s} {migrated_cv2:>5d} keys"
        f"\n  {'EMA gentle reinit':<30s}  applied"
        f"\n  {'─'*50}"
        f"\n  {'Effective matched (standard+migrated)':<30s} {effective:>5d} / {total_new}"
        f"  ({effective/total_new*100:.1f}%)"
        f"\n  {'Still random init':<30s} {still_random:>5d}"
        f"  ({still_random/total_new*100:.1f}%)"
    )

    # 6. Save -----------------------------------------------------------
    msfe.load_state_dict(msfe_sd, strict=True)
    out_name = yaml_path.stem + "-migrated.pt"
    out_path = output_dir / out_name

    # Pack as ultralytics-style checkpoint
    ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": msfe,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {"model": str(yaml_path), "data": ""},
        "date": None,
        "version": "8.2.103",
    }
    torch.save(ckpt, str(out_path))
    print(f"\n  Saved → {out_path}")
    return out_path


# ── CLI ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python migrate_weights.py <yaml> [pretrained.pt]")
        print("Example: python migrate_weights.py yolov8n-scf.yaml")
        sys.exit(1)

    yaml = sys.argv[1]
    pretrained = sys.argv[2] if len(sys.argv) > 2 else "yolov8n.pt"
    migrate(yaml, pretrained)
