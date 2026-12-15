"""Rebuild Figures 4, 5, 6, 8, 9 and 10 of the revised manuscript from results_r2/ (no GPU).

    python scripts/make_paper_figures.py [results_r2] [out_dir]

Figures are sized for one column of the journal layout (3.4 in wide, 300 dpi).
Figure 7 needs the images themselves: see make_figure7_removed_images.py.
"""
import glob, os, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

RES = sys.argv[1] if len(sys.argv) > 1 else 'results_r2'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'paper_figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False})
save = lambda fig, name: (fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches='tight'), plt.close(fig), print('saved', name))

# Figure 4: accuracy of the six pretrained models over five seeds (DCNN omitted for scale)
ma = pd.read_csv(os.path.join(RES, 'table_models_all_runs.csv'))
order = [m for m in pd.read_csv(os.path.join(RES, 'table_models_summary.csv')).model if m != 'DCNN']
fig, ax = plt.subplots(figsize=(3.4, 2.1))
for j, n in enumerate(order):
    v = 100 * ma[ma.model == n].accuracy.values
    ax.scatter(np.full(len(v), j) + np.linspace(-.15, .15, len(v)), v, s=8, color='#4C72B0', alpha=.7, lw=0)
    ax.errorbar(j + .3, v.mean(), yerr=v.std(ddof=1), fmt='D', color='black', ms=3, capsize=2, lw=.8)
    ax.text(j + .3, v.mean() + v.std(ddof=1) + .25, f'{v.mean():.2f}', ha='center', fontsize=6)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=25, ha='right')
ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(88, 96.8)
save(fig, 'figure4_models.png')

# Figure 5: change of each removal arm against its own baseline
rr = pd.read_csv(os.path.join(RES, 'removal_runs_all.csv'))
ks = [5, 41, 50, 100, 200]; pos = {k: i for i, k in enumerate(ks)}
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for a, (c, o, l) in {'toplosses': ('#C44E52', -.18, 'Top Losses removal'), 'random': ('#8C8C8C', 0, 'Random removal'),
                     'conflict': ('#55A868', .18, 'Conflict-pair removal')}.items():
    s = rr[rr.arm == a]; g = 100 * s.gain_vs_baseline / s.n
    ax.scatter([pos[k] + o for k in s.k], g, color=c, s=6, alpha=.5, lw=0)
    m = s.assign(g=g).groupby('k').g.agg(['mean', 'std'])
    ax.errorbar([pos[k] + o for k in m.index], m['mean'], yerr=m['std'], fmt='D', color=c, ms=3.2, capsize=2, lw=.8, label=l)
ax.axhline(0, color='black', lw=.6); ax.set_xticks(range(len(ks))); ax.set_xticklabels([f'k = {k}' for k in ks])
ax.set_xlabel('Training images removed'); ax.set_ylabel('Change vs own baseline (pp)'); ax.legend(frameon=False, loc='lower left')
save(fig, 'figure5_removal.png')

# Figure 6: confusion matrices, seed 42, baseline and Top Losses k = 5
lab = ['BLB', 'BLS', 'BPB', 'Blast', 'BS', 'DH', 'DM', 'Hispa', 'Normal', 'Tungro']
fig, axes = plt.subplots(2, 1, figsize=(3.4, 6.4))
for ax, tag, title in zip(axes, ['ResNet50_baseline_s42', 'ResNet50_toplosses5_s42'], ['Baseline', 'Top Losses, k = 5']):
    cm = np.load(os.path.join(RES, 'runs', f'{tag}_cm.npy'))
    ax.imshow(cm, cmap='Blues')
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=5.5, color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(lab, rotation=60, ha='right', fontsize=6); ax.set_yticklabels(lab, fontsize=6)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{title} ({cm.trace():,}/{cm.sum():,})')
    ax.spines[:].set_visible(True)
plt.tight_layout(); save(fig, 'figure6_confusion_seed42.png')

# Figures 8 and 9: the notebook's Grad-CAM panel (true vs other class), split into classes 1-5 and 6-10
def open_png(path):
    # GitHub copy: large PNGs are stored as lossless horizontal strips in <name>_parts/; stitch them back
    if os.path.exists(path):
        return Image.open(path).convert('RGB')
    base = os.path.splitext(os.path.basename(path))[0]
    parts = sorted(glob.glob(os.path.join(os.path.dirname(path), base + '_parts', base + '_part*of*.png')),
                   key=lambda q: int(re.search(r'_part(\d+)of', q).group(1)))
    if not parts:
        raise FileNotFoundError(path)
    tiles = [Image.open(q).convert('RGB') for q in parts]
    out = Image.new('RGB', (tiles[0].width, sum(t.height for t in tiles))); y = 0
    for t in tiles:
        out.paste(t, (0, y)); y += t.height
    return out

im = open_png(os.path.join(RES, 'gradcam_checks', 'figGC1_true_vs_other_class.png'))
a = np.asarray(im); ink = (a.min(axis=2) < 240).sum(1)
blank = np.where(ink == 0)[0]
mid = blank[np.argmin(np.abs(blank - im.height / 2))]          # blank band nearest the middle
im.crop((0, 0, im.width, mid)).save(os.path.join(OUT, 'figure8_gradcam_classes1-5.png'))
im.crop((0, mid, im.width, im.height)).save(os.path.join(OUT, 'figure9_gradcam_classes6-10.png'))
print('saved figure8/figure9')

# Figure 10: the three Grad-CAM sanity checks
g = pd.read_csv(os.path.join(RES, 'gradcam_checks', 'per_image_true_other_prior.csv'))
sh = pd.read_csv(os.path.join(RES, 'gradcam_checks', 'shifted_crops.csv'))
rd = pd.read_csv(os.path.join(RES, 'gradcam_checks', 'model_randomisation.csv'))
fig, axes = plt.subplots(3, 1, figsize=(3.4, 6.0))
steps = rd.groupby('step').randomised_down_to.first().tolist(); st = rd.groupby('step').spearman
md_, q1, q3 = st.median(), st.quantile(.25), st.quantile(.75)
axes[0].errorbar(range(1, len(steps) + 1), md_, yerr=[md_ - q1, q3 - md_], fmt='o-', ms=3, capsize=2, lw=.8)
axes[0].axhline(0, color='grey', lw=.5); axes[0].set_xticks(range(1, len(steps) + 1)); axes[0].set_xticklabels(steps)
axes[0].set_xlabel('Randomised from the top down to'); axes[0].set_ylabel('Spearman r with\ntrained map')
axes[0].set_title('(a) Model randomisation (median, IQR)')
cols = ['r_true_vs_other', 'r_true_vs_other_image', 'r_true_vs_centre_prior']
axes[1].boxplot([g[c].dropna() for c in cols], widths=.5, flierprops=dict(markersize=2))
axes[1].set_xticks([1, 2, 3]); axes[1].set_xticklabels(['true vs other class\n(same image)', 'true class vs another\nimage, same class', 'true class vs\ncentred Gaussian'], fontsize=6)
axes[1].set_ylabel('Spearman r'); axes[1].set_title('(b) Class and image dependence')
shifts = sorted(sh['shift'].unique())
axes[2].boxplot([sh[sh['shift'] == k].follow_ratio for k in shifts], widths=.5, flierprops=dict(markersize=2))
axes[2].set_xticks(range(1, len(shifts) + 1)); axes[2].set_xticklabels([f'{k} px' for k in shifts])
axes[2].axhline(1, color='green', ls='--', lw=.6); axes[2].axhline(0, color='red', ls='--', lw=.6)
axes[2].set_ylabel('Follow ratio'); axes[2].set_title('(c) Shifted crops: 1 = map follows plant, 0 = stays centred')
plt.tight_layout(); save(fig, 'figure10_gradcam_checks.png')
