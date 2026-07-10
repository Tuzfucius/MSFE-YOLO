"""
图3: 训练集 vs 验证集 mAP@0.5 对比 — 揭示过度参数化双重效应
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 数据 ──────────────────────────────────────────
models = ['YOLOv8n\n(Baseline)', 'EMA', 'FF', 'SCF',
          'EMA+FF', 'SCF+EMA', 'SCF+FF', 'MSFE\n(Full)']

train_map50 = [0.995, 0.891, 0.889, 0.905, 0.859, 0.899, 0.902, 0.896]
val_map50   = [0.811, 0.683, 0.669, 0.677, 0.633, 0.672, 0.683, 0.695]
gap = [a - b for a, b in zip(train_map50, val_map50)]

# ── 样式 ──────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.titlesize': 13, 'axes.labelsize': 12,
    'axes.linewidth': 0.8, 'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

TRAIN_COLOR = '#5B9BD5'  # blue
VAL_COLOR   = '#D97171'  # red

# ═══════════════════════════════════════════════════
# 图3: Train vs Val 分组柱状图 + Gap 折线
# ═══════════════════════════════════════════════════
fig, ax1 = plt.subplots(figsize=(12, 5.5))

x = np.arange(len(models))
width = 0.28

bars1 = ax1.bar(x - width/2, train_map50, width, label='Train mAP@0.5',
                color=TRAIN_COLOR, edgecolor='white', linewidth=0.4, zorder=3)
bars2 = ax1.bar(x + width/2, val_map50, width, label='Val mAP@0.5',
                color=VAL_COLOR, edgecolor='white', linewidth=0.4, zorder=3)

# Annotate gap on bars
for i, (t, v, g) in enumerate(zip(train_map50, val_map50, gap)):
    mid = (t + v) / 2
    ax1.annotate('', xy=(i + width/2, v), xytext=(i - width/2, t),
                 arrowprops=dict(arrowstyle='<->', color='#333333', lw=1.2, shrinkA=0, shrinkB=0))
    ax1.text(i, mid + 0.015, f'gap={g:.3f}', ha='center', va='bottom',
             fontsize=8, color='#333333', fontweight='bold')

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9)
ax1.set_ylabel('mAP@0.5', fontsize=12)
ax1.set_ylim(0.55, 1.06)
ax1.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
ax1.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax1.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=10)

ax1.set_title('Train vs Val mAP@0.5 — Over-Parameterization Double Penalty',
              fontsize=13, fontweight='bold', pad=12)

plt.tight_layout()
path3 = os.path.join(OUTPUT_DIR, 'fig3_train_vs_val.png')
fig.savefig(path3)
fig.savefig(path3.replace('.png', '.svg'))
print(f'Fig3 saved -> {path3}')
plt.close(fig)
