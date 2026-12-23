"""Draw docs/images/finetune_loss.png and checkpoint_error.png from the CSV files in results/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BLUE, INK, MUTED, GRID = '#257de0', '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': ['Malgun Gothic', 'Noto Sans KR', 'sans-serif'], 'axes.unicode_minus': False, 'font.size': 11,
                     'text.color': INK, 'axes.edgecolor': GRID, 'xtick.color': MUTED, 'ytick.color': MUTED})


def rows(name):
    with open(ROOT / 'results' / name, encoding='utf-8') as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def axes(title):
    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=160)
    ax.set_title(title, loc='left', fontsize=13, fontweight='bold', pad=14)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel('추가학습 스텝', color=MUTED)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / 'docs' / 'images' / name, facecolor='white')
    plt.close(fig)


loss = rows('finetune_loss.csv')
fig, ax = axes('추가학습 중 학습 오차 (50스텝 간격, 로그 눈금)')
ax.plot([r['step'] for r in loss], [r['loss'] for r in loss], color=BLUE, linewidth=2, solid_capstyle='round')
ax.set_yscale('log')
ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1], ['0.0001', '0.001', '0.01', '0.1'])
ax.minorticks_off()
for r, dx, dy in ((loss[0], 10, -2), (loss[-1], -30, 10)):
    ax.annotate(f"{r['loss']:.4f}", (r['step'], r['loss']), (dx, dy), textcoords='offset points', color=INK)
save(fig, 'finetune_loss.png')

ck = rows('checkpoint_comparison.csv')
fig, ax = axes('사람 시연과의 평균 관절 오차 (rad, 학습에 쓴 시연 200장면)')
still = ck[0]['stay_still_error_rad']
ax.axhline(still, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
ax.text(5000, still + .0012, f'가만히 있을 때 {still:.3f}', color=MUTED, ha='right', va='bottom')
ax.plot([r['finetune_step'] for r in ck], [r['joint_error_rad'] for r in ck], color=BLUE, linewidth=2, marker='o', markersize=8,
        markeredgecolor='white', markeredgewidth=2, zorder=3)
ax.set_ylim(0, .07)
for r, label, dx, dy, ha in ((ck[0], '학습 전', 10, -3, 'left'), (ck[-1], '4,999스텝', 0, -20, 'right')):
    ax.annotate(f"{label} {r['joint_error_rad']:.3f}", (r['finetune_step'], r['joint_error_rad']), (dx, dy), textcoords='offset points', color=INK, ha=ha)
save(fig, 'checkpoint_error.png')
