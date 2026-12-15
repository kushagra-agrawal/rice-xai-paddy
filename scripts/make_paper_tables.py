"""Rebuild every R2 results table of the manuscript from results_r2/ (no GPU, no images).

    python scripts/make_paper_tables.py [results_r2] [out_dir]

Writes one CSV per table and paper_tables.md with all of them, so each number in the
manuscript can be traced to a file. Table numbers follow the revised manuscript.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

RES = sys.argv[1] if len(sys.argv) > 1 else 'results_r2'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'paper_tables'
os.makedirs(OUT, exist_ok=True)
N_TEST = 1550
md = []


def emit(name, title, df):
    df.to_csv(os.path.join(OUT, f'{name}.csv'), index=False)
    md.append(f'## {title}\n\n' + df.to_markdown(index=False) + '\n')
    print(f'{title}\n{df.to_string(index=False)}\n')


# Table 4 (epochs of the seed-42 runs)
import json
rows = []
for m, tag in [('AlexNet', 'AlexNet_s42'), ('DCNN', 'DCNN_s42'), ('MobileNetV2', 'MobileNetV2_s42'),
               ('GoogLeNet', 'GoogLeNet_s42'), ('VGG16', 'VGG16_s42'), ('Xception', 'Xception_s42'),
               ('ResNet50', 'ResNet50_baseline_s42')]:
    j = json.load(open(os.path.join(RES, 'runs', f'{tag}_metrics.json')))
    rows.append({'Model': m, 'Epochs run': j['epochs_run'], 'Best epoch': j['best_epoch']})
emit('table4_epochs_seed42', 'Table 4 (epochs, seed 42)', pd.DataFrame(rows))

# Table 5 (seven models, mean of five seeds)
s = pd.read_csv(os.path.join(RES, 'table_models_summary.csv'))
t5 = pd.DataFrame({'Model': s.model,
                   'Correct': [f'{m:,.1f} ± {sd:.1f}' for m, sd in zip(s.correct_mean, s.correct_sd)],
                   'Acc. (%)': [f'{100*m:.2f} ± {100*sd:.2f}' for m, sd in zip(s.accuracy_mean, s.accuracy_sd)],
                   'P': s.macro_precision.round(3), 'R': s.macro_recall.round(3),
                   'Spec.': s.macro_specificity.round(3), 'F1': s.macro_f1.round(3)})
emit('table5_models', 'Table 5. Seven models, mean of seeds 42-46', t5)

# Table 6 (ResNet50 against every other model)
mp = pd.read_csv(os.path.join(RES, 'table_models_pairwise_tests.csv'))
rows = []
for _, r in mp[(mp.model_a == 'ResNet50') | (mp.model_b == 'ResNet50')].iterrows():
    first = r.model_a == 'ResNet50'
    other = r.model_b if first else r.model_a
    d = r.mean_diff_correct_a_minus_b * (1 if first else -1)
    better, worse = (r.seeds_a_better, r.seeds_b_better) if first else (r.seeds_b_better, r.seeds_a_better)
    rows.append({'ResNet50 vs': other, 'Mean diff. (images)': f'{d:+.1f}',
                 'Seeds ResNet50 / other better': f'{better} / {worse}' + (f' ({r.seeds_tied} tie)' if r.seeds_tied else ''),
                 'Seeds with McNemar p < 0.05': r['seeds_mcnemar_p_below_0.05'], 'Wilcoxon p': r.wilcoxon_p})
emit('table6_resnet50_pairs', 'Table 6. ResNet50 against the other models', pd.DataFrame(rows))

# Table 7 (latency)
lat = pd.read_csv(os.path.join(RES, 'table_params_latency.csv'))
emit('table7_latency', 'Table 7. Parameters and latency',
     lat[['model', 'params_millions', 'latency_ms_median']].round(2).rename(
         columns={'model': 'Model', 'params_millions': 'Parameters (M)', 'latency_ms_median': 'Latency (ms)'}))

# Table 9 (removal arms per seed)
rr = pd.read_csv(os.path.join(RES, 'removal_runs_all.csv'))
name = lambda a, k: 'Baseline' if a == 'baseline' else {'toplosses': 'TL', 'random': 'RR', 'conflict': 'CL'}[a] + f'-{k}'
piv = rr.pivot_table(index=['arm', 'k'], columns='seed', values='correct')
order = [('baseline', 0)] + [(a, k) for k in (5, 50, 100, 200) for a in ('toplosses', 'random')] + [('conflict', 41), ('random', 41)]
rows = []
for a, k in order:
    g = rr[(rr.arm == a) & (rr.k == k)]
    rows.append({'Arm': name(a, k), **{str(sd): int(piv.loc[(a, k), sd]) for sd in piv.columns},
                 'Mean': round(g.correct.mean(), 1),
                 'Acc. (%)': f'{100*g.accuracy.mean():.2f} ± {100*g.accuracy.std():.2f}'})
emit('table9_removal_per_seed', 'Table 9. Correct test predictions of the removal arms', pd.DataFrame(rows))

# Table 10 (each arm against random removal of the same size)
rows = []
for a, k in [('toplosses', 5), ('toplosses', 50), ('toplosses', 100), ('toplosses', 200), ('conflict', 41)]:
    x = piv.loc[(a, k)]; z = piv.loc[('random', k)]
    d = (x - z).values.astype(float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = 100 * (d.mean() - h) / N_TEST, 100 * (d.mean() + h) / N_TEST
    rows.append({'Comparison': f'{name(a, k)} vs RR-{k}', 'Mean diff. (images)': f'{d.mean():+.1f}',
                 '95% CI (pp)': f'{lo:+.2f} to {hi:+.2f}',
                 'Seeds arm / random better': f'{(d > 0).sum()} / {(d < 0).sum()}',
                 'Wilcoxon p': round(float(stats.wilcoxon(x, z).pvalue), 4)})
emit('table10_removal_vs_random', 'Table 10. Removal arms against random removal', pd.DataFrame(rows))

# Table 11 (per class)
pc = pd.read_csv(os.path.join(RES, 'table_removal_per_class_all_runs.csv'))
g = pc.groupby(['arm', 'k', 'class'])[['precision', 'recall', 'f1']].mean()
b = g.loc[('baseline', 0)]
t11 = b.round(3).reset_index().rename(columns={'class': 'Class', 'precision': 'P', 'recall': 'R', 'f1': 'F1'})
for a, k, lab in [('toplosses', 5, 'ΔF1 TL-5'), ('toplosses', 200, 'ΔF1 TL-200'), ('conflict', 41, 'ΔF1 CL-41')]:
    t11[lab] = (g.loc[(a, k)].f1 - b.f1).round(3).values
emit('table11_per_class', 'Table 11. Per-class baseline and change in F1', t11)

# Table 12 (top 5 of seed 42)
r42 = pd.read_csv(os.path.join(RES, 'runs', 'ranking_s42.csv')).head(5)
emit('table12_top5_seed42', 'Table 12. Five highest-loss training images, seed 42',
     r42[['rank', 'uid', 'true_label', 'pred_label', 'pred_conf', 'loss', 'in_conflict_pair']].round(3))

# Table 13 (conflict enrichment)
e = pd.read_csv(os.path.join(RES, 'table_conflict_enrichment.csv'))
e = e[e.arm == 'toplosses']
emit('table13_conflict_enrichment', 'Table 13. Conflicting-label share among Top Losses images',
     pd.DataFrame({'k': e.k, 'Distinct images': e.distinct_images, 'In a conflicting pair': e.in_conflict_pair,
                   'Proportion (95% CI)': [f'{100*p:.1f}% ({100*l:.1f}-{100*h:.1f})' for p, l, h in zip(e.proportion, e.ci95_low, e.ci95_high)],
                   'Ratio to share in training': e.ratio.round(0).astype(int), 'Binomial p': e.binomial_p}))

open(os.path.join(OUT, 'paper_tables.md'), 'w').write('# Tables of the revised manuscript (R2)\n\n' + '\n'.join(md))
print('wrote', OUT)
