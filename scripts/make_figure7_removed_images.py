"""Figure 7 of the revised manuscript: the five highest-loss training images of seed 42.

Needs the images, so run it on Kaggle (or anywhere the Paddy Doctor train_images folder is available):

    python scripts/make_figure7_removed_images.py results_r2/runs/ranking_s42.csv \
        /kaggle/input/paddy-disease-classification/train_images figure7_top5_seed42.png

In a Kaggle notebook, add the competition data and this repository (or the R2 notebook output)
as inputs, then run the line above in a cell with a leading "!".
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

rank_csv = sys.argv[1] if len(sys.argv) > 1 else 'results_r2/runs/ranking_s42.csv'
img_root = sys.argv[2] if len(sys.argv) > 2 else '/kaggle/input/paddy-disease-classification/train_images'
out = sys.argv[3] if len(sys.argv) > 3 else 'figure7_top5_seed42.png'
k = int(sys.argv[4]) if len(sys.argv) > 4 else 5

r = pd.read_csv(rank_csv).sort_values('rank').head(k)
fig, axes = plt.subplots(k, 1, figsize=(3.4, 2.75 * k))
for ax, (_, row) in zip(axes, r.iterrows()):
    with Image.open(os.path.join(img_root, row.uid)) as im:
        im = im.convert('RGB'); im.thumbnail((900, 900))
        ax.imshow(im)
    ax.axis('off')
    flag = '; conflicting-label pair' if row.in_conflict_pair else ''
    ax.set_title(f"#{int(row['rank'])} {row.uid.split('/')[-1].split('.')[0]}  label: {row.true_label.replace('_', ' ')}\n"
                 f"predicted: {row.pred_label.replace('_', ' ')} ({row.pred_conf:.2f}); loss {row.loss:.2f}{flag}", fontsize=7)
plt.tight_layout()
fig.savefig(out, dpi=300, bbox_inches='tight')
print('saved', out)
