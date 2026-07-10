"""
权重迁移实验可视化（修复文字重叠 + 删除临界点标注）
生成 6 张图，输出到: 新权重迁移可视化结果/
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path

OUT = Path("新权重迁移可视化结果")
OUT.mkdir(parents=True, exist_ok=True)

# ── 全局样式 ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})

PALETTE = {
    "baseline":  "#2E86AB",
    "random":    "#D64545",
    "migrated":  "#F4A261",
    "positive":  "#2A9D8F",
    "negative":  "#E76F51",
    "light":     "#E9C46A",
    "dark":      "#264653",
}


# ══════════════════════════════════════════════════════════════════════
# Figure 1: 权重匹配率 — 迁移前 vs 迁移后
# ══════════════════════════════════════════════════════════════════════
def fig1_matching_rate():
    variants = ["SCF", "SCF+EMA", "SCF+FF", "MSFE\n(Full)"]
    before = [47.8, 19.4, 24.5, 18.1]
    after  = [98.3, 53.1, 66.7, 49.5]

    x = np.arange(len(variants))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, before, w, color=PALETTE["random"], edgecolor="white", label="Before migration")
    b2 = ax.bar(x + w/2, after,  w, color=PALETTE["positive"], edgecolor="white", label="After migration")

    # 差异标注 — 放在柱子上方，有足够空间
    for i, (be, af) in enumerate(zip(before, after)):
        diff = af - be
        ax.annotate(f"+{diff:.1f}pp", (x[i] + w/2, af + 3.5),
                    ha="center", fontsize=11, fontweight="bold", color=PALETTE["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=12)
    ax.set_ylabel("Weight matching rate (%)", fontsize=12)
    ax.set_title("Pretrained weight matching rate: before vs after migration", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=100, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    # 数值标注在柱子内部
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h - 6,
                f"{h:.1f}%", ha="center", fontsize=9, color="white", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h - 6,
                f"{h:.1f}%", ha="center", fontsize=9, color="white", fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "fig1_matching_rate.png")
    plt.close(fig)
    print("  [OK] fig1_matching_rate.png")


# ══════════════════════════════════════════════════════════════════════
# Figure 2: 三数据集 SCF 性能 — baseline vs random vs migrated
# ══════════════════════════════════════════════════════════════════════
def fig2_three_datasets():
    datasets = ["Reflective-Vest\n(320 images)", "Construction-PPE\n(1,132 images)", "Rail-Vest\n(3,222 images)"]
    baseline_vals = [0.811, 0.565, 0.975]
    random_vals   = [0.677, 0.505, 0.959]
    migrated_vals = [0.752, 0.564, 0.976]

    x = np.arange(len(datasets))
    w = 0.22

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.bar(x - w, baseline_vals, w, color=PALETTE["baseline"], edgecolor="white", label="Baseline")
    ax.bar(x,      random_vals,   w, color=PALETTE["random"],   edgecolor="white", label="SCF (random init)")
    ax.bar(x + w,  migrated_vals, w, color=PALETTE["migrated"],  edgecolor="white", label="SCF (migrated)")

    # 降幅/增幅标注 — 使用 offset 避免重叠
    for i in range(len(datasets)):
        diff_random = (random_vals[i] - baseline_vals[i]) / baseline_vals[i] * 100
        diff_mig = (migrated_vals[i] - baseline_vals[i]) / baseline_vals[i] * 100
        color_r = PALETTE["negative"] if diff_random < 0 else PALETTE["positive"]
        color_m = PALETTE["negative"] if diff_mig < 0 else PALETTE["positive"]

        # 放在柱子上方
        ax.annotate(f"{diff_random:+.1f}%", (x[i], random_vals[i]),
                    textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=10, fontweight="bold", color=color_r)
        ax.annotate(f"{diff_mig:+.1f}%", (x[i] + w, migrated_vals[i]),
                    textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=10, fontweight="bold", color=color_m)

        # 改善量 — 两柱之间的上方
        improvement = migrated_vals[i] - random_vals[i]
        mid_x = x[i] + w/2
        ax.annotate(f"recovery\n+{improvement:.3f}", (mid_x, max(random_vals[i], migrated_vals[i])),
                    textcoords="offset points", xytext=(0, 22),
                    ha="center", fontsize=8.5, color=PALETTE["dark"],
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["dark"], alpha=0.9))

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.set_ylabel("mAP@0.5", fontsize=12)
    ax.set_title("SCF performance: Baseline vs Random Init vs Weight Migration", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0.40, 1.08)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_three_datasets.png")
    plt.close(fig)
    print("  [OK] fig2_three_datasets.png")


# ══════════════════════════════════════════════════════════════════════
# Figure 3: 迁移机制分解 — Train vs Val + Gap 分解
# ══════════════════════════════════════════════════════════════════════
def fig3_decomposition():
    models = ["Baseline", "SCF\n(random)", "SCF\n(migrated)", "MSFE\n(random)", "MSFE\n(migrated)"]
    train_vals = [0.995, 0.905, 0.981, 0.896, 0.988]
    val_vals   = [0.811, 0.677, 0.752, 0.695, 0.757]
    gaps = [t - v for t, v in zip(train_vals, val_vals)]

    x = np.arange(len(models))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6),
                                    gridspec_kw={"width_ratios": [2, 1]})

    # 左: Train + Val
    ax1.bar(x - w/2, train_vals, w, color=PALETTE["light"], edgecolor="white", label="Train mAP@0.5")
    ax1.bar(x + w/2, val_vals,   w, color=PALETTE["dark"],  edgecolor="white", label="Val mAP@0.5")

    # 连接线
    for i in range(len(models)):
        ax1.plot([x[i] - w/2, x[i] + w/2], [train_vals[i], val_vals[i]],
                 "k-", linewidth=0.8, alpha=0.35)

    # Gap 标注 — 放在每组右侧空白处，避免挤压
    for i in range(len(models)):
        ax1.annotate(f"gap={gaps[i]:.3f}", (x[i] + w/2 + 0.08, (train_vals[i] + val_vals[i]) / 2),
                     ha="left", fontsize=8.5, color="gray",
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85))

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10)
    ax1.set_ylabel("mAP@0.5", fontsize=12)
    ax1.set_title("Train vs Val: fitting vs generalization", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10, loc="lower left")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0.55, 1.05)

    # 右: Gap only
    colors_gap = [PALETTE["positive"], PALETTE["negative"], PALETTE["negative"],
                  PALETTE["negative"], PALETTE["negative"]]
    bars = ax2.bar(range(len(models)), gaps, color=colors_gap, edgecolor="white", width=0.55)
    ax2.set_xticks(range(len(models)))
    ax2.set_xticklabels([m.replace("\n", " ") for m in models], fontsize=9, rotation=15)
    ax2.set_ylabel("Train-Val Gap", fontsize=12)
    ax2.set_title("Generalization gap (lower is better)", fontsize=13, fontweight="bold")
    ax2.axhline(y=0.184, color=PALETTE["baseline"], linestyle="--", linewidth=1.2,
                label="Baseline gap = 0.184")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    # gap 数值标注放在柱子上方
    for bar, gap in zip(bars, gaps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{gap:.3f}", ha="center", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 0.28)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_decomposition.png")
    plt.close(fig)
    print("  [OK] fig3_decomposition.png")


# ══════════════════════════════════════════════════════════════════════
# Figure 4: Rail-Vest 各类别 — helmet 从拖累源变受益者
# ══════════════════════════════════════════════════════════════════════
def fig4_helmet_reversal():
    categories = ["Helmet\n(small target)", "Person", "Vest"]
    baseline = [0.938, 0.993, 0.994]
    scf_random = [0.899, 0.986, 0.993]
    scf_migrated = [0.941, 0.993, 0.993]

    x = np.arange(len(categories))
    w = 0.23

    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.bar(x - w, baseline,    w, color=PALETTE["baseline"], edgecolor="white", label="Baseline")
    ax.bar(x,      scf_random,  w, color=PALETTE["random"],   edgecolor="white", label="SCF (random init)")
    ax.bar(x + w,  scf_migrated, w, color=PALETTE["migrated"], edgecolor="white", label="SCF (migrated)")

    # helmet 高亮
    ax.axvspan(x[0] - 0.45, x[0] + 0.45, alpha=0.07, color="red",
               label="Helmet: key reversal area")

    # helmet 差值标注 — 使用 offset 避免与柱子重叠
    diff_random = (scf_random[0] - baseline[0]) / baseline[0] * 100
    diff_migrated = (scf_migrated[0] - baseline[0]) / baseline[0] * 100

    ax.annotate(f"{diff_random:+.1f}%\n(harmed by random init)",
                (x[0], scf_random[0]),
                textcoords="offset points", xytext=(0, -28),
                ha="center", fontsize=9.5, color=PALETTE["negative"], fontweight="bold")
    ax.annotate(f"{diff_migrated:+.1f}%\n(benefits from migration)",
                (x[0] + w, scf_migrated[0]),
                textcoords="offset points", xytext=(0, 12),
                ha="center", fontsize=9.5, color=PALETTE["positive"], fontweight="bold")

    # person/vest 无变化标注
    for idx in [1, 2]:
        ax.annotate("(unchanged)", (x[idx], scf_migrated[idx]),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylabel("mAP@0.5", fontsize=12)
    ax.set_title("Rail-Vest per-class performance: Helmet flips from harmed to benefited", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(0.84, 1.025)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_helmet_reversal.png")
    plt.close(fig)
    print("  [OK] fig4_helmet_reversal.png")


# ══════════════════════════════════════════════════════════════════════
# Figure 5: SCF 梯度曲线 (无临界点标注)
# ══════════════════════════════════════════════════════════════════════
def fig5_critical_point():
    train_sizes = [320, 1132, 3222, 6471]
    scf_random = [-16.5, -10.6, -1.6, 1.0]
    scf_migrated = [-7.3, -0.2, 0.1, None]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    # random 线
    ax.plot(train_sizes, scf_random, "o-", color=PALETTE["random"], linewidth=2.5,
            markersize=11, label="SCF (random init)", zorder=3)
    # migrated 线
    migrated_x = train_sizes[:3]
    migrated_y = [y for y in scf_migrated if y is not None]
    ax.plot(migrated_x, migrated_y, "s--", color=PALETTE["positive"], linewidth=2.5,
            markersize=12, markerfacecolor="white", markeredgewidth=2.5,
            label="SCF (migrated)", zorder=4)

    # 数值标注 — 使用 offset 避免重叠
    for i, (x, y_r) in enumerate(zip(train_sizes, scf_random)):
        ax.annotate(f"{y_r:+.1f}%", (x, y_r), textcoords="offset points",
                    xytext=(0 if i < 2 else 10, -16), fontsize=10, color=PALETTE["random"],
                    fontweight="bold")
    for x, y_m in zip(migrated_x, migrated_y):
        offset = (12, 10) if y_m >= 0 else (12, -14)
        ax.annotate(f"{y_m:+.1f}%", (x, y_m), textcoords="offset points",
                    xytext=offset, fontsize=10, color=PALETTE["positive"], fontweight="bold")

    # 零线
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.annotate("negative  |  positive", (2500, 0.3), fontsize=9, color="gray", ha="center")

    # VisDrone 虚线 (迁移版推测)
    ax.plot([3222, 6471], [0.1, 1.0], ":", color=PALETTE["positive"], alpha=0.35, linewidth=1.2)
    ax.annotate("(predicted)", (6471, 1.0), textcoords="offset points",
                xytext=(0, 14), ha="center", fontsize=9, color=PALETTE["positive"],
                fontweight="bold")

    ax.set_xlabel("Training images (log scale)", fontsize=12)
    ax.set_xscale("log")
    ax.set_xticks(train_sizes)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylabel("mAP@0.5 change from baseline (%)", fontsize=12)
    ax.set_title("SCF module: migration shifts the data-efficiency curve upward", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_ylim(-20, 6)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_critical_point.png")
    plt.close(fig)
    print("  [OK] fig5_critical_point.png")


# ══════════════════════════════════════════════════════════════════════
# Figure 6: 综合摘要 — 降幅回收 + 三层原因
# ══════════════════════════════════════════════════════════════════════
def fig6_summary():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

    # 左: 降幅回收 (水平柱状图，避免纵向重叠)
    models_label = ["SCF", "MSFE"]
    random_loss  = [16.5, 14.3]
    recovered    = [9.2, 7.6]
    remaining    = [7.3, 6.7]

    y = np.arange(len(models_label))
    h = 0.5

    ax1.barh(y, recovered, h, color=PALETTE["migrated"], edgecolor="white",
             label=f"Recovered by migration ({recovered[0]}pp / {recovered[1]}pp)")
    ax1.barh(y, remaining, h, left=recovered, color=PALETTE["random"], edgecolor="white",
             alpha=0.7, label=f"Remaining degradation ({remaining[0]}% / {remaining[1]}%)")

    for i in range(len(models_label)):
        ax1.text(recovered[i]/2, y[i], f"Recovered\n{recovered[i]}pp",
                 ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        ax1.text(recovered[i] + remaining[i]/2, y[i], f"Still\n{remaining[i]}%",
                 ha="center", va="center", fontsize=10, color="white", fontweight="bold")
        ax1.text(random_loss[i] + 0.5, y[i], f"Original: -{random_loss[i]}%",
                 ha="left", va="center", fontsize=10, fontweight="bold", color=PALETTE["dark"])

    ax1.set_yticks(y)
    ax1.set_yticklabels(models_label, fontsize=12)
    ax1.set_xlabel("mAP@0.5 degradation (%)", fontsize=12)
    ax1.set_title("Reflective-Vest 320: degradation recovery", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9, loc="lower right")
    ax1.set_xlim(0, 22)
    ax1.invert_yaxis()

    # 右: 三层原因
    layers = ["Init. deficiency\n(fixable, solved)", "Param. complexity\n(partially fixable)", "Data insufficiency\n(needs more data)"]
    scf_contrib  = [56, 25, 19]
    msfe_contrib = [53, 20, 27]

    x2 = np.arange(len(layers))
    w2 = 0.3

    ax2.bar(x2 - w2/2, scf_contrib,  w2, color=PALETTE["migrated"], edgecolor="white", label="SCF")
    ax2.bar(x2 + w2/2, msfe_contrib, w2, color=PALETTE["positive"], edgecolor="white",
            alpha=0.65, label="MSFE")

    for i in range(len(layers)):
        ax2.text(x2[i] - w2/2, scf_contrib[i] + 1.5, f"{scf_contrib[i]}%",
                 ha="center", fontsize=11, fontweight="bold", color=PALETTE["migrated"])
        ax2.text(x2[i] + w2/2, msfe_contrib[i] + 1.5, f"{msfe_contrib[i]}%",
                 ha="center", fontsize=11, fontweight="bold", color=PALETTE["positive"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(layers, fontsize=10)
    ax2.set_ylabel("Contribution to total degradation (%)", fontsize=12)
    ax2.set_title("Three-layer decomposition of module failure (estimated)", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.set_ylim(0, 68)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig6_summary.png")
    plt.close(fig)
    print("  [OK] fig6_summary.png")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating weight migration visualizations...\n")
    fig1_matching_rate()
    fig2_three_datasets()
    fig3_decomposition()
    fig4_helmet_reversal()
    fig5_critical_point()
    fig6_summary()
    print(f"\nDone -> {OUT.resolve()}/")
