"""Standalone plotting utilities for MSFE-YOLO ablation results.

This module is intentionally decoupled from training and inference code. It only
reads saved CSV/image artifacts under MSFE-YOLO-Ablation and renders matplotlib
figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = DEFAULT_PROJECT_ROOT / "MSFE-YOLO-Ablation"
DEFAULT_VARIANTS = (
    "baseline",
    "scf",
    "ema",
    "ff",
    "scf_ema",
    "scf_ff",
    "ema_ff",
    "full",
)

METRIC_LABELS = {
    "test_map50": "Test mAP50",
    "test_map50_95": "Test mAP50-95",
    "test_precision": "Test Precision",
    "test_recall": "Test Recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
    "train/box_loss": "Train Box Loss",
    "train/cls_loss": "Train Cls Loss",
    "train/dfl_loss": "Train DFL Loss",
    "val/box_loss": "Val Box Loss",
    "val/cls_loss": "Val Cls Loss",
    "val/dfl_loss": "Val DFL Loss",
}

PALETTE = ["#2F6B9A", "#D89C34", "#5A8F61", "#B85C5C", "#7C5BB0", "#8F5A4D", "#C95EA8", "#777777"]


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "font.size": 10,
        }
    )


def read_results_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]
    return df


def latest_epoch_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the latest continuous epoch segment.

    Ultralytics may append a new run to an existing results.csv when exist_ok is
    enabled. Keeping the latest segment avoids drawing a false line from the end
    of the previous run back to epoch 1.
    """
    if "epoch" not in df.columns or df.empty:
        return df.reset_index(drop=True)

    epochs = pd.to_numeric(df["epoch"], errors="coerce")
    reset_positions = np.flatnonzero(epochs.diff().fillna(1) <= 0)
    start_pos = int(reset_positions[-1]) if len(reset_positions) else 0
    return df.iloc[start_pos:].reset_index(drop=True)


def existing_variants(run_root: Path, variants: tuple[str, ...] = DEFAULT_VARIANTS) -> list[str]:
    return [variant for variant in variants if (run_root / variant / "results.csv").exists()]


def load_variant_histories(run_root: Path, variants: tuple[str, ...] = DEFAULT_VARIANTS) -> dict[str, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}
    for variant in existing_variants(run_root, variants):
        histories[variant] = latest_epoch_segment(read_results_csv(run_root / variant / "results.csv"))
    return histories


def final_valid_row(df: pd.DataFrame, columns: list[str]) -> pd.Series | None:
    available = [col for col in columns if col in df.columns]
    if not available:
        return None
    numeric = df[available].apply(pd.to_numeric, errors="coerce")
    valid = numeric.dropna(how="all")
    if valid.empty:
        return None
    return valid.iloc[-1]


def save_or_show(fig, save_path: Path, show: bool) -> Path:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_summary_bar(summary_df: pd.DataFrame, save_path: Path, show: bool = False) -> Path | None:
    metrics_to_plot = ["test_map50", "test_map50_95", "test_precision", "test_recall"]
    if summary_df.empty:
        print("No local_training_summary.csv found; skip summary bar chart.")
        return None

    available_metrics = [metric for metric in metrics_to_plot if metric in summary_df.columns]
    if not available_metrics or "variant" not in summary_df.columns:
        print("Summary file does not contain expected metric columns; skip summary bar chart.")
        return None

    plot_df = summary_df.copy()
    plot_df[available_metrics] = plot_df[available_metrics].apply(pd.to_numeric, errors="coerce")
    sort_metric = "test_map50_95" if "test_map50_95" in available_metrics else available_metrics[0]
    plot_df = plot_df.dropna(subset=available_metrics, how="all").sort_values(sort_metric, ascending=False)
    if plot_df.empty:
        print("Summary metrics are empty; skip summary bar chart.")
        return None

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(plot_df))
    width = min(0.18, 0.72 / max(1, len(available_metrics)))
    for i, metric in enumerate(available_metrics):
        offset = (i - (len(available_metrics) - 1) / 2) * width
        ax.bar(
            x + offset,
            plot_df[metric],
            width=width,
            label=METRIC_LABELS.get(metric, metric),
            color=PALETTE[i % len(PALETTE)],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["variant"].astype(str), rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Local test metric comparison")
    ax.set_ylabel("score")
    ax.legend(ncol=min(4, len(available_metrics)), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save_or_show(fig, save_path, show)


def plot_final_metrics_from_results(histories: dict[str, pd.DataFrame], save_path: Path, show: bool = False) -> Path | None:
    metrics = ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"]
    rows = []
    for variant, df in histories.items():
        row = final_valid_row(df, metrics)
        if row is not None:
            rows.append({"variant": variant, **{metric: row.get(metric, np.nan) for metric in metrics}})

    if not rows:
        print("No final metrics found in results.csv files; skip final metric chart.")
        return None

    plot_df = pd.DataFrame(rows)
    plot_df[metrics] = plot_df[metrics].apply(pd.to_numeric, errors="coerce")
    plot_df = plot_df.sort_values("metrics/mAP50-95(B)", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(plot_df))
    width = 0.18
    for i, metric in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2) * width
        ax.bar(x + offset, plot_df[metric], width=width, label=METRIC_LABELS.get(metric, metric), color=PALETTE[i])
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["variant"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Final validation metrics from results.csv")
    ax.set_ylabel("score")
    ax.legend(ncol=4, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return save_or_show(fig, save_path, show)


def plot_history_grid(
    histories: dict[str, pd.DataFrame],
    metric_groups: list[tuple[str, str]],
    save_path: Path,
    title: str,
    show: bool = False,
) -> Path | None:
    if not histories:
        print("No results.csv files found; skip curve plotting.")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=False)
    axes = axes.reshape(-1)
    plotted_any = False
    for ax, (metric, label) in zip(axes, metric_groups):
        for variant, df in histories.items():
            if metric not in df.columns:
                continue
            y = pd.to_numeric(df[metric], errors="coerce")
            if y.dropna().empty:
                continue
            x = pd.to_numeric(df["epoch"], errors="coerce") if "epoch" in df.columns else pd.Series(np.arange(1, len(df) + 1))
            valid = x.notna() & y.notna()
            if not valid.any():
                continue
            ax.plot(x[valid], y[valid], linewidth=1.8, label=variant)
            plotted_any = True
        ax.set_title(label)
        ax.set_xlabel("epoch")
        ax.set_ylabel("score" if "metrics/" in metric else "loss")
        ax.grid(alpha=0.25)

    if not plotted_any:
        plt.close(fig)
        print(f"No plottable columns found for {title}; skip curve plotting.")
        return None

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=min(8, len(labels)), frameon=False)
    fig.suptitle(title, y=0.98, fontsize=14)
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    return save_or_show(fig, save_path, show)


def display_artifact_image_grid(
    run_root: Path,
    image_name: str,
    save_path: Path,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    max_variants: int = 8,
    show: bool = False,
) -> Path | None:
    image_paths = [(variant, run_root / variant / image_name) for variant in existing_variants(run_root, variants)]
    image_paths = [(variant, path) for variant, path in image_paths if path.exists()][:max_variants]
    if not image_paths:
        print(f"No {image_name} images found; skip image grid.")
        return None

    cols = 2
    rows = int(np.ceil(len(image_paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (variant, image_path) in zip(axes, image_paths):
        image = Image.open(image_path).convert("RGB")
        ax.imshow(image)
        ax.set_title(f"{variant} / {image_name}", fontsize=10)
        ax.axis("off")
    for ax in axes[len(image_paths) :]:
        ax.axis("off")
    fig.tight_layout()
    return save_or_show(fig, save_path, show)


def generate_all_figures(
    run_root: Path = DEFAULT_RUN_ROOT,
    output_dir: Path | None = None,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    show: bool = False,
) -> list[Path]:
    configure_matplotlib()
    run_root = Path(run_root)
    output_dir = Path(output_dir) if output_dir is not None else run_root / "figures"
    summary_path = run_root / "local_training_summary.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    histories = load_variant_histories(run_root, variants)

    figure_paths = [
        plot_summary_bar(summary_df, output_dir / "local_metrics_comparison.png", show=show),
        plot_final_metrics_from_results(histories, output_dir / "local_final_metrics_from_results.png", show=show),
        plot_history_grid(
            histories,
            [
                ("metrics/recall(B)", METRIC_LABELS["metrics/recall(B)"]),
                ("metrics/precision(B)", METRIC_LABELS["metrics/precision(B)"]),
                ("metrics/mAP50-95(B)", METRIC_LABELS["metrics/mAP50-95(B)"]),
                ("metrics/mAP50(B)", METRIC_LABELS["metrics/mAP50(B)"]),
            ],
            output_dir / "local_metric_curves.png",
            "MSFE-YOLO ablation metric curves from results.csv",
            show=show,
        ),
        plot_history_grid(
            histories,
            [
                ("val/dfl_loss", METRIC_LABELS["val/dfl_loss"]),
                ("val/cls_loss", METRIC_LABELS["val/cls_loss"]),
                ("val/box_loss", METRIC_LABELS["val/box_loss"]),
                ("train/box_loss", METRIC_LABELS["train/box_loss"]),
            ],
            output_dir / "local_loss_curves.png",
            "MSFE-YOLO ablation loss curves from results.csv",
            show=show,
        ),
        display_artifact_image_grid(run_root, "PR_curve.png", output_dir / "local_pr_curve_grid.png", variants=variants, show=show),
        display_artifact_image_grid(run_root, "F1_curve.png", output_dir / "local_f1_curve_grid.png", variants=variants, show=show),
    ]

    created = [path for path in figure_paths if path is not None]
    print(f"Loaded results.csv experiments: {len(histories)}")
    print(f"Figure directory: {output_dir}")
    print("Created figures:")
    for figure_path in created:
        print(f"- {figure_path}")
    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw MSFE-YOLO ablation figures from saved artifacts.")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT, help="Directory that contains ablation run artifacts.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for generated figures.")
    parser.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS), help="Variant order to include.")
    parser.add_argument("--show", action="store_true", help="Display figures interactively after saving.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_all_figures(
        run_root=args.run_root,
        output_dir=args.output_dir,
        variants=tuple(args.variants),
        show=args.show,
    )


if __name__ == "__main__":
    main()
