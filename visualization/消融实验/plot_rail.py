"""
Rail-Vest (3222) 可视化 — 论文风格
图4: 四模型 × 4 指标分组柱状图
图5: 五数据集 EMA/SCF 梯度 — 数据量 vs 模块增益
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.titlesize': 13, 'axes.labelsize': 12,
    'axes.linewidth': 0.8, 'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

BLUE   = '#5B9BD5'
YELLOW = '#EDB867'
GREEN  = '#6BA87A'
RED    = '#D97171'
COLORS_4 = [BLUE, YELLOW, GREEN, RED]
GRAY = '#95a5a6'
DARK = '#2c3e50'

# ═══════════════════════════════════════════════════
# 图4: Rail-Vest 四模型分组柱状图
# ═══════════════════════════════════════════════════
models = ['YOLOv8n\n(Baseline)', 'EMA', 'SCF', 'MSFE\n(Full)']

# mAP@0.5 per class
all_map50 = [0.975, 0.956, 0.959, 0.959]
vest      = [0.994, 0.993, 0.993, 0.993]
person    = [0.993, 0.986, 0.986, 0.986]
helmet    = [0.938, 0.888, 0.899, 0.897]

fig, ax = plt.subplots(figsize=(11, 5.5))
x = np.arange(len(models))
width = 0.18

metrics = [all_map50, vest, person, helmet]
labels  = ['all mAP@0.5', 'vest mAP@0.5', 'person mAP@0.5', 'helmet mAP@0.5']

for i, (vals, lbl) in enumerate(zip(metrics, labels)):
    offset = (i - 1.5) * width
    ax.bar(x + offset, vals, width, label=lbl,
           color=COLORS_4[i], edgecolor='white', linewidth=0.4)

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel('mAP@0.5', fontsize=12)
ax.set_ylim(0.82, 1.02)
ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Baseline reference line + annotation
ax.axhline(y=0.975, color=DARK, linestyle=':', linewidth=1.2, alpha=0.5)
ax.text(2.8, 0.977, 'Baseline 0.975', fontsize=8, color=DARK, ha='right', style='italic')

ax.legend(loc='lower left', frameon=True, framealpha=0.9, fontsize=9, ncol=4)
ax.set_title('Rail-Vest Ablation — 3,222 Railway Surveillance Images (YOLOv8n)',
             fontsize=13, fontweight='bold', pad=12)

plt.tight_layout()
path4 = os.path.join(OUTPUT_DIR, 'fig4_rail_ablation.png')
fig.savefig(path4)
fig.savefig(path4.replace('.png', '.svg'))
plt.close(fig)
print(f'Fig4: {path4}')

# ═══════════════════════════════════════════════════
# 图5: 五数据集 EMA/SCF 梯度
# ═══════════════════════════════════════════════════

datasets     = ['Reflective-\nVest (320)', 'Construction-\nPPE (1,132)', 'Rail-Vest\n(3,222)', 'VisDrone\n(6,471)']
train_sizes  = [320, 1132, 3222, 6471]

ema_gains = [-15.8, -7.4, -1.9, +0.2]
scf_gains = [-16.5, -10.6, -1.6, +1.0]

fig, ax = plt.subplots(figsize=(10, 5.5))

x_pos = np.arange(len(datasets))
width = 0.32

bars_ema = ax.bar(x_pos - width/2, ema_gains, width, label='EMA',
                  color=BLUE, edgecolor='white', linewidth=0.4, zorder=3)
bars_scf = ax.bar(x_pos + width/2, scf_gains, width, label='SCF',
                  color=RED, edgecolor='white', linewidth=0.4, zorder=3)

# Annotate
for bar, val in zip(bars_ema, ema_gains):
    y = bar.get_height()
    offset = 1.2 if y >= 0 else -4
    ax.text(bar.get_x() + bar.get_width()/2, y + offset,
            f'{val:+.1f}%', ha='center', fontsize=9, fontweight='bold',
            color='#2c3e50' if y >= 0 else '#c0392b')

for bar, val in zip(bars_scf, scf_gains):
    y = bar.get_height()
    offset = 1.2 if y >= 0 else -1.5
    ax.text(bar.get_x() + bar.get_width()/2, y + offset,
            f'{val:+.1f}%', ha='center', fontsize=9, fontweight='bold',
            color='#2c3e50' if y >= 0 else '#c0392b')

# Zero line
ax.axhline(y=0, color=DARK, linewidth=0.8, zorder=2)


ax.set_xticks(x_pos)
ax.set_xticklabels(datasets, fontsize=9)
ax.set_ylabel('mAP@0.5 Change vs Baseline (%)', fontsize=12)
ax.set_ylim(-22, 5)
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.legend(loc='lower right', frameon=True, framealpha=0.9, fontsize=10)

ax.set_title('Module Gain vs Training Data Scale — EMA & SCF Across 5 Datasets',
             fontsize=13, fontweight='bold', pad=12)


plt.tight_layout()
path5 = os.path.join(OUTPUT_DIR, 'fig5_dataset_gradient.png')
fig.savefig(path5)
fig.savefig(path5.replace('.png', '.svg'))
plt.close(fig)
print(f'Fig5: {path5}')

print('Done.')
