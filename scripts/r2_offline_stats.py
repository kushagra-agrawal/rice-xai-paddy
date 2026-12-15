"""Revision-2 statistics that need no GPU and no images: they use only the CSV files already in this repository.

    python scripts/r2_offline_stats.py            # run from the repository root

Reviewer 2, comment 5: images and groups behind the conflicting-label pairs (e.g. the 57 blast/downy mildew pairs),
                       and the 8-of-21 proportion with an exact 95% confidence interval.
Reviewer 2, comment 6: leakage measured inside ONE image-level split: accuracy on test images that have a
                       near-duplicate in the training partition versus test images that have none.
Reviewer 1, comment 1: how groups that contain more than one label were placed in the split.

Writes CSV tables and a JSON summary to results_r2_offline/.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
V2 = os.path.join(ROOT, "results")                      # group-aware split (reported results)
V1 = os.path.join(ROOT, "results_image_level_split")    # image-level split (leakage comparison)
OUT = os.path.join(ROOT, "results_r2_offline")
os.makedirs(OUT, exist_ok=True)
summary = {}

man = pd.read_csv(os.path.join(V2, "split_manifest.csv"))
pairs = pd.read_csv(os.path.join(V2, "near_duplicate_pairs.csv"))
conf = pairs[~pairs.same_class].copy()
conf["labels"] = ["/".join(sorted(ab)) for ab in zip(conf.class_a, conf.class_b)]
grp, part = dict(zip(man.uid, man.group)), dict(zip(man.uid, man.partition))

# ---- conflicting-label pairs by label combination
rows = []
for lab, g in conf.groupby("labels"):
    u = sorted(set(g.uid_a) | set(g.uid_b))
    rows.append({"labels": lab, "pairs": len(g), "distinct_images": len(u), "groups": len({grp[x] for x in u}),
                 **{p: sum(part[x] == p for x in u) for p in ("train", "val", "test")},
                 **{f"images_{c}": sum(x.split("/")[0] == c for x in u) for c in lab.split("/")},
                 "hamming_counts": json.dumps(g.hamming.value_counts().sort_index().to_dict())})
t = pd.DataFrame(rows).sort_values("pairs", ascending=False)
t.to_csv(os.path.join(OUT, "conflict_pairs_by_label_combination.csv"), index=False)
u_all = sorted(set(conf.uid_a) | set(conf.uid_b))
summary["conflict_pairs"] = {"pairs": len(conf), "distinct_images": len(u_all), "groups": len({grp[x] for x in u_all}),
                             "by_partition": {p: sum(part[x] == p for x in u_all) for p in ("train", "val", "test")},
                             "by_hamming": conf.hamming.value_counts().sort_index().to_dict()}
print(t.to_string(index=False))

# ---- groups that contain more than one label
nlab = man.groupby("group")["class"].nunique()
mixed = man[man.group.isin(nlab[nlab > 1].index)]
g = mixed.groupby("group")
maj = g["class"].agg(lambda s: s.value_counts().iloc[0])
mg = pd.DataFrame({"size": g.size(), "partition": g.partition.first(), "minority_label_images": g.size() - maj,
                   "labels": g["class"].agg(lambda s: json.dumps(s.value_counts().to_dict()))})
mg.to_csv(os.path.join(OUT, "mixed_label_groups.csv"))
summary["mixed_label_groups"] = {"groups": len(mg), "images": int(mg["size"].sum()),
                                 "minority_label_images": int(mg.minority_label_images.sum()),
                                 "groups_by_partition": mg.partition.value_counts().to_dict(),
                                 "images_by_partition": mixed.partition.value_counts().to_dict()}
mixed_uids = set(mixed.uid)
acc_mixed = []
for f in sorted(glob.glob(os.path.join(V2, "runs", "ResNet50_baseline_s*_predictions.csv"))):
    p = pd.read_csv(f); w = p.uid.isin(mixed_uids)
    acc_mixed.append({"run": os.path.basename(f).replace("_predictions.csv", ""), "n_test_in_mixed_groups": int(w.sum()),
                      "correct_in_mixed_groups": int(p.correct[w].sum())})
summary["resnet50_baseline_on_test_images_in_mixed_groups"] = acc_mixed

# ---- 8 of 21: share of Top Losses images that belong to a conflicting-label pair
tl = pd.read_csv(os.path.join(V2, "top_losses_removed_images.csv"))
train_conf = {x for x in u_all if part[x] == "train"}
n_train = int((man.partition == "train").sum())
k, n = int(tl.uid.drop_duplicates().isin(train_conf).sum()), int(tl.uid.nunique())
p0 = len(train_conf) / n_train
bt = stats.binomtest(k, n, p0)
lo, hi = bt.proportion_ci(0.95, method="exact")
wl, wh = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
summary["top_losses_enrichment"] = {"in_conflict_pair": k, "distinct_removed": n, "proportion": k / n,
                                    "clopper_pearson_95": [lo, hi], "wilson_95": [wl, wh],
                                    "training_images_in_conflict_pairs": len(train_conf), "training_images": n_train,
                                    "share_in_training": p0, "ratio": (k / n) / p0, "ratio_ci": [lo / p0, hi / p0],
                                    "binomial_p_two_sided": bt.pvalue}

# ---- leakage inside the image-level split (v1)
xp = pd.read_csv(os.path.join(V1, "near_duplicates_cross_partition.csv"))
leaky = set(xp[(xp.partition_a == "test") & (xp.partition_b == "train")].uid_a) | \
        set(xp[(xp.partition_b == "test") & (xp.partition_a == "train")].uid_b)
rows = []
for f in sorted(glob.glob(os.path.join(V1, "runs", "*_predictions.csv"))):
    p = pd.read_csv(f); w = p.uid.isin(leaky)
    rows.append({"run": os.path.basename(f).replace("_predictions.csv", ""), "n_test": len(p),
                 "n_with_near_dup_in_train": int(w.sum()), "correct_with": int(p.correct[w].sum()),
                 "acc_with": p.correct[w].mean(), "n_without": int((~w).sum()), "correct_without": int(p.correct[~w].sum()),
                 "acc_without": p.correct[~w].mean(), "acc_all": p.correct.mean(),
                 "diff_pp": 100 * (p.correct[w].mean() - p.correct[~w].mean())})
lk = pd.DataFrame(rows)
lk.to_csv(os.path.join(OUT, "leakage_within_image_level_split.csv"), index=False)
print(lk.round(4).to_string(index=False))
b = lk[lk.run.str.startswith("ResNet50_baseline")]
summary["leakage_within_split_resnet50_baseline"] = {
    "seeds": len(b), "acc_with_mean": b.acc_with.mean(), "acc_with_sd": b.acc_with.std(),
    "acc_without_mean": b.acc_without.mean(), "acc_without_sd": b.acc_without.std(),
    "diff_pp_mean": b.diff_pp.mean(), "diff_pp_sd": b.diff_pp.std(), "seeds_positive": int((b.diff_pp > 0).sum()),
    "effect_on_whole_test_set_pp": 100 * (b.acc_all.mean() - b.acc_without.mean()),
    "wilcoxon_p": float(stats.wilcoxon(b.acc_with, b.acc_without).pvalue) if len(b) > 1 else None}

json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=float)
print(json.dumps(summary, indent=2, default=float))
