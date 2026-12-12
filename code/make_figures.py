"""Generate paper figures (vector PDF) from exported data."""
import json, matplotlib
from decimal import Decimal, ROUND_HALF_UP
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 8.5,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'legend.frameon': False,
    'pdf.fonttype': 42,
})

d = json.load(open('code/figdata.json'))

# ===================== Figure 2: saturation evidence =====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.10))

# ---- (a) reliability diagram -------------------------------------------
stated, acc = d['bins'], d['acc']
cc, ce = d['cnt_correct'], d['cnt_error']
xs, ys, ss = [], [], []
for i in range(len(stated)):
    tot = cc[i] + ce[i]
    if tot == 0:
        continue
    xs.append(stated[i])
    ys.append(acc[i])
    ss.append(tot)

ax1.plot([0, 1], [0, 1], ls='--', lw=0.7, color='0.45', zorder=1,
         label='perfect calibration')
sz = [12 + 240 * (n / max(ss)) ** 0.85 for n in ss]
ax1.scatter(xs, ys, s=sz, facecolor='0.35', edgecolor='black', linewidth=0.6,
            zorder=3, label='observed')
# 连一条趋势线
ax1.plot(xs, ys, lw=0.8, color='black', alpha=0.45, zorder=2)

ax1.annotate('97% of fields\nstated 0.994\nactual 0.853',
             xy=(0.95, 0.853), xytext=(0.60, 0.60),
             fontsize=7.6, ha='left',
             arrowprops=dict(arrowstyle='->', lw=0.6, color='0.3',
                             shrinkA=1, shrinkB=2))
ax1.set_xlim(0.45, 1.03)
ax1.set_ylim(0.15, 1.02)
ax1.set_xlabel('stated confidence (bin midpoint)')
ax1.set_ylabel('empirical accuracy')
ax1.set_title('(a) Reliability of OCR confidence', fontsize=9, pad=4)
ax1.legend(loc='upper left', fontsize=7.4, handletextpad=0.4, borderpad=0.2,
           markerscale=0.35, labelspacing=0.3)
ax1.text(0.47, 0.20, 'ECE = 0.149', fontsize=8)

# ---- (b) per-document AUROC vs saturation ------------------------------
sat = np.array([x[0] for x in d['docs']])
au = np.array([x[1] for x in d['docs']])
nf = np.array([x[2] for x in d['docs']])
below = au < 0.5

ax2.axhline(0.5, ls='--', lw=0.8, color='0.4')
ax2.scatter(sat[~below], au[~below], s=9, facecolor='0.62',
            edgecolor='0.25', linewidth=0.35, alpha=0.85, label='above chance')
ax2.scatter(sat[below], au[below], s=16, marker='^', facecolor='white',
            edgecolor='black', linewidth=0.6, label='below chance')
ax2.set_xlabel('document saturation rate')
ax2.set_ylabel('per-document AUROC')
ax2.set_title('(b) Where confidence stops working', fontsize=9, pad=4)
ax2.set_xlim(-0.03, 1.03)
ax2.set_ylim(-0.02, 1.04)
ax2.legend(loc='lower left', fontsize=7.4, handletextpad=0.3, borderpad=0.2)
ax2.text(0.02, 0.97, '18/134 below chance', fontsize=7.4, va='top')

fig.tight_layout(pad=0.25, w_pad=2.0)
fig.savefig('latex/fig_saturation.pdf', bbox_inches='tight')
plt.close(fig)

# ===================== Figure 3: results ================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.05),
                              gridspec_kw={'width_ratios': [1.0, 1.35]})

# ---- (a) stratified AUROC ----------------------------------------------
# Plain Unicode instead of mathtext: matplotlib's mathtext emits Type 3
# fonts in PDF, which Elsevier's artwork rules do not accept.
groups = ['low\n(<0.8)', 'high\n(\u22650.8)']
base = [0.7075, 0.6855]
adapt = [0.7130, 0.7202]
x = np.arange(2)
w = 0.34
ax1.bar(x - w / 2, base, w, label='confidence only', facecolor='0.78',
        edgecolor='black', linewidth=0.6, hatch='///')
ax1.bar(x + w / 2, adapt, w, label='adaptive fusion (ours)', facecolor='0.32',
        edgecolor='black', linewidth=0.6)
def r3(x):
    # round-half-up to 3 dp from a string, avoiding binary-float .3f bias
    # (e.g. 0.7130-0.7075 = 0.0055 must render as +0.006, not +0.005)
    g = round(x, 4)
    return Decimal(str(g)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)
for i, (b, a) in enumerate(zip(base, adapt)):
    ax1.annotate(f'+{r3(a - b)}', xy=(i, max(a, b) + 0.016),
                 ha='center', fontsize=7, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(groups, fontsize=7.6)
ax1.set_ylim(0.62, 0.815)
ax1.set_ylabel('error-detection AUROC')
ax1.set_title('(a) Gain appears where saturation is high', fontsize=9, pad=4)
ax1.legend(loc='upper left', fontsize=6.8, handletextpad=0.4, borderpad=0.25,
           ncol=2, columnspacing=0.7, handlelength=1.3)

# ---- (b) downstream deltas --------------------------------------------
labels = ['SER\nconf-gate', 'SER\nadaptive', 'RE\nconf-gate', 'RE\nadaptive']
vals = [0.9, -1.8, 4.4, 5.5]
colors = ['0.76', '0.32', '0.76', '0.32']
hatches = ['///', '', '///', '']
y = np.arange(len(vals))[::-1]
bars = ax2.barh(y, vals, height=0.62, color=colors, edgecolor='black',
                linewidth=0.6)
for b, h in zip(bars, hatches):
    b.set_hatch(h)
ax2.axvline(0, color='black', lw=0.8)
for yy, v in zip(y, vals):
    ax2.text(v + (0.25 if v >= 0 else -0.25), yy, f'{v:+.1f}',
             va='center', ha='left' if v >= 0 else 'right', fontsize=7.6)
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=7.6)
ax2.set_xlim(-4.5, 9.5)
ax2.set_xlabel('F1 change vs. training on all fields (points)')
ax2.set_title('(b) Curation value depends on the task', fontsize=9, pad=4)

fig.tight_layout(pad=0.25, w_pad=2.0)
fig.savefig('latex/fig_results.pdf', bbox_inches='tight')
plt.close(fig)
print('figures written')
