# Rice leaf disease classification on Paddy Doctor: Revision 2 code and results

This folder reproduces every result of the second revision of the manuscript *Leakage-Controlled Evaluation of Rice Leaf Disease Classification on Paddy Doctor with a Controlled Test of Top Losses Cleaning*.

## Contents

| Path | What it is |
|---|---|
| `Rice_XAI_R2_Experiments.ipynb` | Kaggle notebook that produces all R2 results: duplicate-aware split, seven models × 5 seeds, Top Losses / random / conflict-pair removal × 5 seeds, Grad-CAM sanity checks, statistics, manual-audit sheets |
| `results_r2/` | Output of that notebook (unzip `results_r2_all.zip` here): split manifest, duplicate and near-duplicate lists, full Top Losses rankings, per-image predictions, confusion matrices and histories of all 90 runs, all tables |
| `scripts/make_paper_tables.py` | Rebuilds Tables 4–7 and 9–13 of the manuscript from `results_r2/` |
| `scripts/make_paper_figures.py` | Rebuilds Figures 4, 5, 6, 8, 9 and 10 from `results_r2/` |
| `scripts/make_figure7_removed_images.py` | Builds Figure 7 (top-5 training images of seed 42); needs the images, so run it on Kaggle |
| `scripts/r2_offline_stats.py` | Table 8b (leakage within the image-level split) and the conflicting-label counts, from the R1 result files `results/` and `results_image_level_split/` |
| `Rice_XAI_Revision_Experiments.ipynb`, `Rice_XAI_Experiments_v1_image_level_split.ipynb`, `results/`, `results_image_level_split/` | R1 files, kept unchanged; the image-level split is still used for Table 8 and Table 8b |

## Reproduce the experiments (Kaggle, about 10 hours on one T4)

1. Kaggle → Create → New Notebook → File → Import Notebook → `Rice_XAI_R2_Experiments.ipynb`.
2. Add Input → Competitions → *Paddy Doctor: Paddy Disease Classification*. Settings: Accelerator **GPU T4 x1**, Internet **on**.
3. **Save Version → Save & Run All (Commit)**. The run continues on Kaggle's servers after the browser is closed. Do not use Run All in the interactive editor.
4. When it is complete, download `results_r2_all.zip` from the Output tab.

The notebook stops starting new training runs after `MAX_HOURS = 11` so that finished results are always saved. If the last cell lists missing runs, add the notebook's own output as an input and commit again: finished runs are reused (a stored run is reused only when its configuration fingerprint matches) and only the missing ones are trained.

Optional smoke test: set `QUICK_TEST = True` in the first cell (about 15 minutes; results go to `results_r2_QUICKTEST/` and never mix with the real run).

Seeds are fixed (split seed 42; training seeds 42–46). cuDNN autotuning and mixed precision are enabled for speed, so a rerun gives very close but not bit-identical numbers.

## Rebuild the paper's tables and figures (any computer, no GPU)

```bash
pip install -r requirements-analysis.txt
python scripts/make_paper_tables.py results_r2 paper_tables      # paper_tables/paper_tables.md + one CSV per table
python scripts/make_paper_figures.py results_r2 paper_figures
python scripts/r2_offline_stats.py .                              # Table 8b, conflicting-label counts
```

## Where each result of the manuscript comes from

| Manuscript | File in `results_r2/` |
|---|---|
| Table 3, Figure 2 | `split_manifest.csv`, `table_unique_images_per_class_and_partition.csv` |
| Section 3.2 (near-duplicates, 107 conflicting pairs, 57 blast/downy mildew pairs) | `near_duplicate_pairs.csv`, `table_conflict_pairs_by_label_combination.csv`, `table_mixed_label_groups.csv` |
| Table 4 | `runs/*_s42_metrics.json` |
| Table 5, Figure 4 | `table_models_summary.csv`, `table_models_all_runs.csv` |
| Table 6 | `table_models_pairwise_tests.csv` |
| Table 7 | `table_params_latency.csv` |
| Table 9, Figure 5 | `removal_runs_all.csv`, `table_removal_summary.csv` |
| Table 10 | `table_removal_vs_random_across_seeds.csv`, `table_removal_paired_tests_per_seed.csv` |
| Table 11 | `table_removal_per_class_all_runs.csv` |
| Figure 6 | `runs/ResNet50_baseline_s42_cm.npy`, `runs/ResNet50_toplosses5_s42_cm.npy` |
| Table 12, Figure 7 | `runs/ranking_s42.csv` |
| Table 13 | `table_conflict_enrichment.csv`, `removed_images_all_arms.csv`, `runs/ranking_s*.csv` |
| Figures 8–10, Section 4.7 | `gradcam_checks/` |
| Manual check of near-duplicates (Section 3.2) | `manual_audit/` (PDF sheets and forms; filled forms give agreement and Cohen's κ when added back as input) |

Every run directory entry `runs/<tag>_*` holds the per-image predictions (`_predictions.csv`), the confusion matrix (`_cm.npy`), per-class metrics (`_per_class.csv`), the training history (`_history.csv`) and a summary with the configuration fingerprint (`_metrics.json`).

## Data

Images: Kaggle competition *Paddy Doctor: Paddy Disease Classification*, training release (10,407 images, ten classes), https://www.kaggle.com/competitions/paddy-disease-classification/data. The images are not redistributed here.
