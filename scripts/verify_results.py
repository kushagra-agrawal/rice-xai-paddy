"""Check the Revision 2 results against the manuscript, step by step.

    python scripts/verify_results.py                       # results_r2/ in this repository
    python scripts/verify_results.py --files               # also check every file against results_r2/SHA256SUMS.txt
    python scripts/verify_results.py --zip results_r2_all.zip   # check a Kaggle output zip against the original run
    python scripts/verify_results.py --rerun my_results_r2 # your own Kaggle rerun (unzipped), with tolerances

What is checked
  A. Dataset and split (no training involved). These must match exactly, also after a rerun.
  B. Training results. Exact for the published results; for a rerun, accuracies must fall
     within a tolerance, because GPU training with mixed precision is not bit-identical.
  C. The claims the manuscript makes from these results. They should hold in both cases.

Exit code 0 when everything passes, 1 otherwise. No GPU and no images are needed.
"""
import argparse, hashlib, json, os, sys, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXPECTED = os.path.join(REPO, 'evidence', 'expected_results.json')


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def compute(res):
    """Every number that is checked, computed from the result files only."""
    rd = lambda f: pd.read_csv(os.path.join(res, f))
    v = {}
    summ = json.load(open(os.path.join(res, 'run_summary_r2.json')))
    man, pairs = rd('split_manifest.csv'), rd('near_duplicate_pairs.csv')

    # A. dataset and split
    v['A.images_in_release'] = int(summ['N_SRC'])
    v['A.exact_duplicate_copies_removed'] = int(summ['N_SRC'] - len(man))
    v['A.unique_images'] = int(len(man))
    for p in ['train', 'val', 'test']:
        v[f'A.{p}_images'] = int((man.partition == p).sum())
    v['A.near_duplicate_pairs'] = int(len(pairs))
    v['A.near_duplicate_groups_size_2plus'] = int((man.group.value_counts() > 1).sum())
    v['A.groups_split_across_partitions'] = int((man.groupby('group').partition.nunique() > 1).sum())
    v['A.md5_shared_across_partitions'] = int((man.groupby('md5').partition.nunique() > 1).sum())
    conf = pairs[~pairs.same_class.astype(bool)].copy()
    cuids = pd.unique(pd.concat([conf.uid_a, conf.uid_b]))
    g = dict(zip(man.uid, man.group)); part = dict(zip(man.uid, man.partition))
    v['A.conflicting_label_pairs'] = int(len(conf))
    v['A.images_in_conflicting_pairs'] = int(len(cuids))
    v['A.groups_with_conflicting_pairs'] = int(len({g[u] for u in cuids}))
    v['A.training_images_in_conflicting_pairs'] = int(sum(part[u] == 'train' for u in cuids))
    conf['labels'] = ['/'.join(sorted(ab)) for ab in zip(conf.class_a, conf.class_b)]
    bd = conf[conf.labels == 'blast/downy_mildew']
    bdu = pd.unique(pd.concat([bd.uid_a, bd.uid_b]))
    v['A.blast_downy_pairs'] = int(len(bd))
    v['A.blast_downy_images'] = int(len(bdu))
    mix = rd('table_mixed_label_groups.csv')
    v['A.mixed_label_groups'] = int(len(mix))
    v['A.images_in_mixed_label_groups'] = int(mix['size'].sum())

    # B. training results
    ms = rd('table_models_summary.csv').set_index('model')
    for m in ms.index:
        v[f'B.T5.accuracy_pct.{m}'] = round(100 * ms.loc[m, 'accuracy_mean'], 2)
        v[f'B.T5.accuracy_sd_pct.{m}'] = round(100 * ms.loc[m, 'accuracy_sd'], 2)
    rr = rd('removal_runs_all.csv')
    rr['tag'] = [('Baseline' if a == 'baseline' else {'toplosses': 'TL', 'random': 'RR', 'conflict': 'CL'}.get(a, a) + f'-{k}')
                 for a, k in zip(rr.arm, rr.k)]
    for (t, s), c in rr.set_index(['tag', 'seed']).correct.items():
        v[f'B.T9.correct.{t}.s{s}'] = int(c)
    for t, a in rr.groupby('tag').accuracy.mean().items():
        v[f'B.T9.accuracy_pct.{t}'] = round(100 * a, 2)
    vr = rd('table_removal_vs_random_across_seeds.csv')
    for _, r in vr.iterrows():
        lab = ('CL' if 'onflict' in r.comparison else 'TL') + f'-{int(r.k)}'
        v[f'B.T10.mean_diff_images.{lab}'] = round(float(r.mean_difference_correct), 1)
        v[f'B.T10.wilcoxon_p.{lab}'] = round(float(r.wilcoxon_p), 4)
    rk = rd(os.path.join('runs', 'ranking_s42.csv')).sort_values('rank')
    v['B.T12.top5_uids_seed42'] = ';'.join(rk.uid.head(5))
    ce = rd('table_conflict_enrichment.csv')
    for _, r in ce[ce.arm == 'toplosses'].iterrows():
        v[f'B.T13.distinct_images.k{int(r.k)}'] = int(r.distinct_images)
        v[f'B.T13.in_conflict_pair.k{int(r.k)}'] = int(r.in_conflict_pair)
    gc = json.load(open(os.path.join(res, 'gradcam_checks', 'done.json')))
    for k in ['r_true_vs_other_median', 'r_true_vs_other_image_median', 'r_true_vs_centre_prior_median']:
        v[f'B.gradcam.{k}'] = round(float(gc[k]), 3)
    v['B.runs_completed'] = int(sum(summ['runs_available'].values()))
    v['B.runs_missing'] = int(len(summ['runs_missing']))

    # C. claims of the manuscript
    pw = rd('table_models_pairwise_tests.csv')
    xr = pw[((pw.model_a == 'Xception') & (pw.model_b == 'ResNet50')) | ((pw.model_a == 'ResNet50') & (pw.model_b == 'Xception'))]
    v['C.Xception_vs_ResNet50_not_significant (Wilcoxon p >= 0.05)'] = bool((xr.wilcoxon_p >= 0.05).all())
    top2 = set(ms.accuracy_mean.sort_values(ascending=False).index[:2])
    v['C.Xception_and_ResNet50_are_the_top_two'] = top2 == {'Xception', 'ResNet50'}
    base = rr[rr.tag == 'Baseline'].set_index('seed').correct
    for t in ['TL-50', 'TL-200']:
        x = rr[rr.tag == t].set_index('seed').correct
        v[f'C.{t}_below_baseline_in_every_seed'] = bool((x < base.loc[x.index]).all())
    v['C.no_removal_arm_beats_random (all Wilcoxon p >= 0.05)'] = bool((vr.wilcoxon_p >= 0.05).all())
    tl5 = ce[(ce.arm == 'toplosses') & (ce.k == 5)].iloc[0]
    v['C.conflict_pairs_overrepresented_in_TL-5 (ratio > 10)'] = bool(tl5.ratio > 10)
    v['C.no_near_duplicate_group_crosses_partitions'] = v['A.groups_split_across_partitions'] == 0
    return v


def tolerance(key, exp):
    """Allowed difference for a rerun. None means exact."""
    if key.startswith(('A.', 'C.')) or key == 'B.runs_missing':
        return None
    if key.startswith('B.T5.accuracy_pct.'):
        sd = exp.get(key.replace('accuracy_pct', 'accuracy_sd_pct'), 0)
        return max(0.5, sd)                                  # percentage points
    if key.startswith('B.T9.accuracy_pct.'):
        return 0.6
    return 'skip'                                            # per-seed values, p-values, rankings: not comparable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', nargs='?', default=os.path.join(REPO, 'results_r2'))
    ap.add_argument('--rerun', metavar='DIR', help='results_r2 folder from your own Kaggle run (tolerance mode)')
    ap.add_argument('--files', action='store_true', help='check every file against results_r2/SHA256SUMS.txt')
    ap.add_argument('--zip', metavar='ZIP', help='check a downloaded results_r2_all.zip against the original run')
    a = ap.parse_args()
    ok = True

    if a.zip:
        print(f'== Kaggle output zip: {a.zip}')
        want = open(os.path.join(REPO, 'evidence', 'kaggle_run', 'results_r2_all.zip.sha256')).read().split()[0]
        got = sha256(a.zip)
        same_zip = got == want
        print(f'  zip SHA-256 {"matches the original run" if same_zip else "differs (expected for a new run; comparing contents)"}')
        ref = dict(l.split(None, 1)[::-1] for l in open(os.path.join(REPO, 'evidence', 'kaggle_run', 'results_r2_all_contents.sha256')).read().splitlines() if l.strip())
        ref = {k.strip(): v for k, v in ref.items()}
        with zipfile.ZipFile(a.zip) as z:
            names = [n for n in z.namelist() if not n.endswith('/')]
            diff = [n for n in names if hashlib.sha256(z.read(n)).hexdigest() != ref.get(n)]
        print(f'  {len(names) - len(diff)} of {len(names)} files identical to the original run')
        if diff:
            print('  different or new:', ', '.join(diff[:10]), '...' if len(diff) > 10 else '')
        ok &= same_zip or not diff

    res = a.rerun or a.results
    if a.files and not a.rerun:
        print(f'== File integrity: {res}')
        bad, n = [], 0
        for line in open(os.path.join(res, 'SHA256SUMS.txt')):
            h, f = line.rstrip('\n').split('  ', 1); n += 1
            p = os.path.join(res, f)
            if not os.path.exists(p) or sha256(p) != h:
                bad.append(f)
        print(f'  {n - len(bad)} of {n} files match SHA256SUMS.txt')
        for f in bad[:20]:
            print('  MISMATCH', f)
        ok &= not bad

    exp = json.load(open(EXPECTED))['values']
    got = compute(res)
    mode = 'rerun (tolerances for training results)' if a.rerun else 'published results (exact)'
    print(f'== Numbers and claims: {res}  [{mode}]')
    counts = {'pass': 0, 'fail': 0, 'skip': 0}
    for sec, title in [('A', 'A. Dataset and split'), ('B', 'B. Training results'), ('C', 'C. Claims of the manuscript')]:
        print(f'\n{title}')
        for k in [k for k in exp if k.startswith(sec + '.')]:
            e, g_ = exp[k], got.get(k)
            tol = tolerance(k, exp) if a.rerun else None
            if tol == 'skip':
                counts['skip'] += 1
                continue
            if tol is None:
                good = g_ == e
            else:
                good = g_ is not None and abs(g_ - e) <= tol + 1e-9
            counts['pass' if good else 'fail'] += 1
            ok &= good
            tol_s = f' (±{tol:g})' if isinstance(tol, (int, float)) else ''
            print(f'  {"PASS" if good else "FAIL"}  {k[2:]:<62} paper {e!s:<14} found {g_!s}{tol_s}')
    print(f"\n{counts['pass']} passed, {counts['fail']} failed" + (f", {counts['skip']} per-seed values not compared in rerun mode" if counts['skip'] else ''))
    print('RESULT:', 'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
