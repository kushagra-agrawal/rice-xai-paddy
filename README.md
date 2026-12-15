# Leakage-Controlled Evaluation of Rice Leaf Disease Classification on Paddy Doctor with a Controlled Test of Top Losses Cleaning

Code, data split and complete results for the manuscript

> Jain, S., Agrawal, K., Gharibian, L., & Yogarayan, S. *Leakage-Controlled Evaluation of Rice Leaf Disease Classification on Paddy Doctor with a Controlled Test of Top Losses Cleaning*. Journal of Computational and Cognitive Engineering (revised manuscript, Revision 2).

The study trains seven CNNs on the Paddy Doctor training release under a split that keeps exact and near-duplicate images out of the test set, tests Top Losses cleaning against random removal of the same number of images, measures near-duplicate leakage, and checks Grad-CAM maps with sanity tests.

**Start here:** [`REPRODUCE.md`](REPRODUCE.md) checks every reported number in six ordered steps, from a 10-second file check to a full rerun on Kaggle. [`README_R2.md`](README_R2.md) describes the Revision 2 notebook, its results in `results_r2/`, and the scripts that rebuild every table and figure of the manuscript.

## Versions in this repository

| Files | Revision | Used in the current manuscript for |
|---|---|---|
| `Rice_XAI_R2_Experiments.ipynb`, `results_r2/`, `scripts/` | Revision 2 (current) | All results except Tables 8 and 8b |
| `Rice_XAI_Experiments_v1_image_level_split.ipynb`, `results_image_level_split/` | Revision 1 | Leakage analysis only (Section 4.3, Tables 8 and 8b) |
| `Rice_XAI_Revision_Experiments.ipynb`, `results/` | Revision 1 | Superseded by Revision 2; kept unchanged for the record |

The Revision 1 files are unchanged from commit `dbc4474`.

## Main results (Revision 2, test set n = 1,550, seeds 42 to 46)

| Result | Value |
|---|---|
| Best models | Xception 95.35% ± 0.46, ResNet50 95.29% ± 0.45 (not different) |
| Top Losses removal vs random removal | No budget (k = 5, 50, 100, 200) and no conflict-pair removal outperformed random removal |
| Label conflicts in the top-5 Top Losses lists | 5 of 18 distinct images (27.8%; 95% CI 9.7% to 53.5%) vs 0.53% of training images |
| Leakage within one image-level split (ResNet50) | +0.57 ± 0.17 percentage points |
| Grad-CAM | Depends on trained weights, but dominated by a centre bias (median r = 0.79 with a centred Gaussian) |

## Data

The images are **not** included. Download them from the Kaggle competition **Paddy Doctor: Paddy Disease Classification**: https://www.kaggle.com/competitions/paddy-disease-classification/data. Only the training release is used (10,407 images, ten classes). `results_r2/split_manifest.csv` lists every image with its class, partition, MD5 hash and near-duplicate group.

## License

Code: MIT (see `LICENSE`). The images remain subject to the terms of the Kaggle competition and the Paddy Doctor dataset.
