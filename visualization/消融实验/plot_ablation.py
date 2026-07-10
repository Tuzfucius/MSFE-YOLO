"""
消融实验可视化 — 论文风格
图1: 四指标分组柱状图 (mAP50 | mAP50-95 | Precision | Recall)
图2: mAP@0.5 降序排列 + 参数增量折线
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

# ── 数据 ──────────────────────────────────────────
models = ['YOLOv8n\n(Baseline)', 'EMA', 'FF', 'SCF',
          'EMA+FF', 'SCF+EMA', 'SCF+FF', 'MSFE\n(Full)']

mAP50   = [0.811, 0.683, 0.669, 0.677, 0.633, 0.672, 0.683, 0.695]
mAP5095 = [0.512, 0.379, 0.375, 0.387, 0.358, 0.371, 0.389, 0.381]
P       = [0.799, 0.718, 0.753, 0.678, 0.716, 0.745, 0.726, 0.667]
R       = [0.767, 0.624, 0.569, 0.587, 0.548, 0.579, 0.584, 0.660]

params      = [3.01, 3.02, 4.60, 4.06, 4.62, 4.07, 5.66, 5.67]  # M
param_delta = [0, 0.4, 53.6, 35.2, 54.0, 35.4, 88.5, 88.6]       # %

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 样式配置 ──────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# 低饱和蓝 / 黄 / 绿 / 红（论文风，打印友好）
BLUE   = '#5B9BD5'   # mAP@0.5
YELLOW = '#EDB867'   # mAP@0.5:0.95
GREEN  = '#6BA87A'   # Precision
RED    = '#D97171'   # Recall

COLORS = [BLUE, YELLOW, GREEN, RED]
HATCHES = ['', '', '', '']

# ═══════════════════════════════════════════════════
# 图1: 四指标分组柱状图
# ═══════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5.5))

x = np.arange(len(models))
width = 0.18
metrics = [mAP50, mAP5095, P, R]
labels = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']

for i, (vals, lbl) in enumerate(zip(metrics, labels)):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, vals, width, label=lbl,
                  color=COLORS[i], edgecolor='white', linewidth=0.4,
                  hatch=HATCHES[i])

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Ablation Study — Reflective-Vest-400 (YOLOv8n, 320 train / 80 val)',
             fontsize=13, fontweight='bold', pad=12)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Baseline reference line
ax.axhline(y=0.811, color='#2c3e50', linestyle=':', linewidth=1.2, alpha=0.6)
ax.text(len(models)-0.5, 0.811+0.01, 'Baseline mAP@0.5=0.811',
        fontsize=8, color='#2c3e50', ha='right', va='bottom', style='italic')

ax.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=9,
          ncol=4, edgecolor='#ccc')

plt.tight_layout()
path1 = os.path.join(OUTPUT_DIR, 'fig1_ablation_metrics.png')
fig.savefig(path1)
fig.savefig(path1.replace('.png', '.svg'))
print(f'图1 saved → {path1}')
plt.close(fig)

# ═══════════════════════════════════════════════════
# 图2: mAP@0.5 降序排列 + 参数增量折线
# ═══════════════════════════════════════════════════
# Sort by mAP50 descending
order = np.argsort(mAP50)[::-1]
models_sorted = [models[i].replace('\n', ' ') for i in order]
map50_sorted = [mAP50[i] for i in order]
delta_sorted = [param_delta[i] for i in order]

fig, ax1 = plt.subplots(figsize=(12, 5.5))

# Bars
bars = ax1.bar(range(len(models_sorted)), map50_sorted, width=0.55,
               color=['#2c3e50' if i == 0 else '#95a5a6' for i in range(len(models_sorted))],
               edgecolor='white', linewidth=0.4, zorder=3)

# Annotate mAP values
for i, (bar, val) in enumerate(zip(bars, map50_sorted)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    # delta annotation
    if i > 0:
        delta = (val - 0.811) / 0.811 * 100
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.030,
                 f'{delta:+.1f}%', ha='center', va='bottom', fontsize=7.5,
                 color='#c0392b', style='italic')

# Baseline line
ax1.axhline(y=0.811, color='#2c3e50', linestyle='--', linewidth=1, alpha=0.5, zorder=2)
ax1.text(0.5, 0.814, 'Baseline 0.811', fontsize=8, color='#2c3e50', ha='left', va='bottom')

# Param delta line on twin axis
ax2 = ax1.twinx()
line = ax2.plot(range(len(models_sorted)), delta_sorted, 'o-',
                color='#e74c3c', linewidth=1.5, markersize=7, zorder=4, label='Param Δ%')
for i, d in enumerate(delta_sorted):
    if d > 0:
        ax2.annotate(f'{d:.0f}%', (i, d), textcoords="offset points",
                     xytext=(0, 10), ha='center', fontsize=7.5, color='#e74c3c')

ax1.set_xticks(range(len(models_sorted)))
ax1.set_xticklabels(models_sorted, fontsize=10)
ax1.set_ylabel('mAP@0.5', fontsize=12)
ax2.set_ylabel('Parameter Increase (%)', fontsize=12, color='#e74c3c')
ax2.tick_params(axis='y', labelcolor='#e74c3c')
ax1.set_ylim(0.55, 0.88)
ax2.set_ylim(-5, 105)
ax1.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)

ax1.set_title('mAP@0.5 vs Parameter Overhead (Sorted Descending)',
              fontsize=13, fontweight='bold', pad=12)

# Combined legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2c3e50', label='Baseline'),
    Patch(facecolor='#95a5a6', label='With MSFE Modules'),
    plt.Line2D([0], [0], color='#e74c3c', marker='o', linewidth=1.5, label='Param Δ%'),
]
ax1.legend(handles=legend_elements, loc='upper right', frameon=True, framealpha=0.9, fontsize=9)

plt.tight_layout()
path2 = os.path.join(OUTPUT_DIR, 'fig2_map50_vs_params.png')
fig.savefig(path2)
fig.savefig(path2.replace('.png', '.svg'))
print(f'图2 saved → {path2}')
plt.close(fig)

print('\n✅ 两张图已生成 (PNG + SVG)')
