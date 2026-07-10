#!/usr/bin/env python3
"""
Paper Comparison Charts Generator — MSFE-YOLOv8
Reads all results.csv from runs/detect/rv_*/ and generates
publication-ready comparison figures.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from pathlib import Path
import os
os.environ["MPLBACKEND"] = "Agg"

# ============================================================
# Configuration
# ============================================================
RUNS_DIR = Path("runs/detect")

# Experiments to include (directory name -> display label)
EXPERIMENTS = {
    # Small model
    "rv_baseline":     "YOLOv8s (baseline)",
    "rv_scf":          "YOLOv8s + SCF",
    "rv_ema":          "YOLOv8s + EMA",
    # Nano model
    "rv_baseline_n":   "YOLOv8n (baseline)",
    "rv_scf_n":        "YOLOv8n + SCF",
    "rv_ema_n":        "YOLOv8n + EMA",
    "rv_ff_n":         "YOLOv8n + FF",
    "rv_msfe_n":       "YOLOv8n + MSFE",
    # Overfitting exploration
    "rv_msfe_aug":     "n+MSFE +aug",
    "rv_msfe_freeze":  "n+MSFE +freeze",
    # Early stopping
    "rv_baseline_es":  "YOLOv8n +ES",
    "rv_scf_es":       "YOLOv8n+SCF +ES+cosLR",
}

# Output directory
OUT_DIR = Path("paper_figures")
OUT_DIR.mkdir(exist_ok=True)

# Style
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})


def load_results(exp_dir):
    """Load YOLO results.csv and return the best epoch row."""
    csv_path = RUNS_DIR / exp_dir / "results.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df


def get_best_metrics(df):
    """Get best mAP metrics from a results dataframe."""
    if df is None:
        return None, None, None
    best_idx = df["metrics/mAP50(B)"].idxmax()
    return (
        float(df.loc[best_idx, "metrics/mAP50(B)"]),
        float(df.loc[best_idx, "metrics/mAP50-95(B)"]),
        int(best_idx) + 1,  # epoch number
    )


def get_final_metrics(df):
    """Get final epoch mAP metrics."""
    if df is None:
        return None, None
    last = df.iloc[-1]
    return float(last["metrics/mAP50(B)"]), float(last["metrics/mAP50-95(B)"])


# ============================================================
# Load all data
# ============================================================
print("[INFO] Loading experiment data...")
data = {}
for exp_dir, label in EXPERIMENTS.items():
    df = load_results(exp_dir)
    if df is not None:
        best50, best5095, best_epoch = get_best_metrics(df)
        data[label] = {
            "df": df,
            "best_mAP50": best50,
            "best_mAP5095": best5095,
            "best_epoch": best_epoch,
        }
        print(f"  {label}: mAP@0.5={best50:.4f} @ epoch {best_epoch}")
    else:
        print(f"  {label}: SKIPPED (no results.csv)")


# ============================================================
# Figure 1: Ablation Bar Chart — mAP@0.5
# ============================================================
def plot_ablation_bar(data, title, filename):
    """Horizontal bar chart comparing mAP@0.5 across experiments."""
    fig, ax = plt.subplots(figsize=(10, 5))

    labels = list(data.keys())
    values = [data[l]["best_mAP50"] for l in labels]
    colors = []
    for l in labels:
        if "baseline" in l.lower() and "es" not in l.lower():
            colors.append("#2ecc71")
        elif "scf" in l.lower() or "ema" in l.lower() or "ff" in l.lower() or "msfe" in l.lower():
            colors.append("#e74c3c")
        elif "aug" in l.lower() or "freeze" in l.lower() or "es" in l.lower():
            colors.append("#f39c12")
        else:
            colors.append("#3498db")

    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor="white", height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("mAP@0.5")
    ax.set_title(title)

    # Value labels
    for i, (bar, v) in enumerate(zip(bars, values)):
        if v is not None:
            ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8, fontweight="bold")

    ax.set_xlim(0, max(filter(None, values)) * 1.15)
    # Baseline reference line
    baseline_val = values[0] if values else 0.8
    ax.axvline(x=baseline_val, color="green", linestyle="--", alpha=0.4, linewidth=1)
    ax.text(baseline_val + 0.003, len(labels) - 0.5, "best baseline",
            fontsize=7, color="green", alpha=0.7)

    plt.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300)
    plt.close(fig)
    print(f"  Saved: {filename}")


plot_ablation_bar(data, "MSFE-YOLOv8 Ablation Study — mAP@0.5 (Reflective-Vest-400)",
                  "fig1_ablation_mAP50.png")


# ============================================================
# Figure 2: Scatter — Parameter Increase vs mAP Decline
# ============================================================
def plot_param_vs_decline():
    """Scatter plot showing parameter increase ratio vs mAP decline."""
    # Hardcoded from experiment data
    param_data = {
        "s+SCF":   (37, 10.7),
        "s+EMA":   (17, 10.4),
        "n+SCF":   (37, 13.5),
        "n+EMA":   (17, 12.4),
        "n+FF":    (22, 12.9),
        "n+MSFE":  (40, 13.9),
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    for label, (dp, dm) in param_data.items():
        color = "#3498db" if label.startswith("s") else "#e74c3c"
        ax.scatter(dp, dm, color=color, s=80, zorder=5)
        ax.annotate(label, (dp + 1, dm), fontsize=8, color=color, fontweight="bold")

    # Linear fit
    xs = np.array([v[0] for v in param_data.values()])
    ys = np.array([v[1] for v in param_data.values()])
    z = np.polyfit(xs, ys, 1)
    x_fit = np.linspace(15, 45, 50)
    ax.plot(x_fit, np.polyval(z, x_fit), "--", color="gray", alpha=0.6, linewidth=1)
    ax.text(25, 12.5, f"slope ≈ {z[0]:.2f}%/%, r≈{np.corrcoef(xs, ys)[0,1]:.3f}",
            fontsize=9, color="gray")

    ax.set_xlabel("Parameter Increase (%)")
    ax.set_ylabel("mAP@0.5 Decline (%)")
    ax.set_title("Parameter Increase vs Overfitting Severity")
    ax.set_xlim(10, 50)
    ax.set_ylim(8, 16)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_param_vs_decline.png", dpi=300)
    plt.close(fig)
    print("  Saved: fig2_param_vs_decline.png")


plot_param_vs_decline()


# ============================================================
# Figure 3: Training Curves — mAP@0.5 over epochs
# ============================================================
def plot_training_curves(data, exp_groups, title, filename):
    """Plot mAP@0.5 curves for selected experiments."""
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]
    for i, (label, color) in enumerate(zip(exp_groups, colors)):
        if label not in data:
            continue
        df = data[label]["df"]
        epochs = range(1, len(df) + 1)
        ax.plot(epochs, df["metrics/mAP50(B)"], color=color, linewidth=1.5, label=label)
        # Mark best epoch
        best_ep = data[label]["best_epoch"]
        best_val = data[label]["best_mAP50"]
        ax.scatter(best_ep, best_val, color=color, s=30, zorder=10)
        ax.annotate(f"{best_val:.3f}", (best_ep + 1, best_val), fontsize=7, color=color)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP@0.5")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300)
    plt.close(fig)
    print(f"  Saved: {filename}")


# Nano models comparison
nano_group = ["YOLOv8n (baseline)", "YOLOv8n + SCF", "YOLOv8n + EMA", "YOLOv8n + FF"]
plot_training_curves(data, nano_group,
                     "Training Curves — YOLOv8n Module Comparison",
                     "fig3_nano_training_curves.png")

# Overfitting exploration
of_group = ["YOLOv8n (baseline)", "YOLOv8n + MSFE", "n+MSFE +aug", "n+MSFE +freeze"]
plot_training_curves(data, of_group,
                     "Overfitting Countermeasure Comparison",
                     "fig4_overfitting_exploration.png")


# ============================================================
# Figure 5: Summary Table as CSV for paper
# ============================================================
def export_summary_csv(data):
    """Export a clean summary table for direct inclusion in paper."""
    rows = []
    for label, d in data.items():
        rows.append({
            "Experiment": label,
            "mAP@0.5": f"{d['best_mAP50']:.4f}",
            "mAP@0.5:0.95": f"{d['best_mAP5095']:.4f}",
            "Best Epoch": d["best_epoch"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary_table.csv", index=False)
    print(f"  Saved: summary_table.csv ({len(rows)} rows)")


export_summary_csv(data)


# ============================================================
# Figure 6: Model Scale Comparison — s baseline vs n baseline
# ============================================================
def plot_scale_comparison(data):
    """Side-by-side comparison of YOLOv8s and YOLOv8n baselines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    for ax, s_label, n_label, title in [
        (ax1, "YOLOv8s (baseline)", "YOLOv8n (baseline)", "Baseline Comparison"),
        (ax2, "YOLOv8s + SCF", "YOLOv8n + SCF", "SCF Comparison"),
    ]:
        if s_label in data:
            df_s = data[s_label]["df"]
            ax.plot(range(1, len(df_s)+1), df_s["metrics/mAP50(B)"],
                    color="#3498db", linewidth=1.5, label="YOLOv8s (11.1M)")
            ax.scatter(data[s_label]["best_epoch"], data[s_label]["best_mAP50"],
                      color="#3498db", s=40, zorder=10)
        if n_label in data:
            df_n = data[n_label]["df"]
            ax.plot(range(1, len(df_n)+1), df_n["metrics/mAP50(B)"],
                    color="#e74c3c", linewidth=1.5, label="YOLOv8n (3.0M)")
            ax.scatter(data[n_label]["best_epoch"], data[n_label]["best_mAP50"],
                      color="#e74c3c", s=40, zorder=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP@0.5")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_scale_comparison.png", dpi=300)
    plt.close(fig)
    print("  Saved: fig5_scale_comparison.png")


plot_scale_comparison(data)


print(f"\n[DONE] All figures saved to {OUT_DIR.resolve()}/")
print("  fig1_ablation_mAP50.png     — main ablation bar chart")
print("  fig2_param_vs_decline.png   — overfitting linearity")
print("  fig3_nano_training_curves.png — nano model curves")
print("  fig4_overfitting_exploration.png — aug vs freeze")
print("  fig5_scale_comparison.png   — s vs n baseline")
print("  summary_table.csv           — full results table")
