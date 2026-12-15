# Reproducing the Revision 2 results

This guide lets anyone check that the results reported in *Leakage-Controlled Evaluation of Rice Leaf Disease Classification on Paddy Doctor with a Controlled Test of Top Losses Cleaning* (Revision 2) come from this code and these result files. Follow the steps in order. Each step builds on the one before it, and you can stop at any step.

| Step | What it shows | Time | Needs |
|---|---|---|---|
| 1. Get the repository | You have the exact files we published | 1 min | git |
| 2. Check the files | No result file has changed since the Kaggle run | 10 s | Python 3 |
| 3. Check every number | 129 numbers and claims in the paper match the result files | 10 s | Python 3, pandas |
| 4. Rebuild tables and figures | Every results table and figure can be rebuilt from the files | 2 min | Python 3 |
| 5. Check where the files came from | The files are the output of the notebook in this repository | 5 min | a text editor |
| 6. Rerun everything | Training the models again gives the same findings | about 10 h | free Kaggle account with GPU |

Steps 1 to 5 need no GPU and no images.

---

## Step 1. Get the repository

```bash
git clone https://github.com/kushagra-agrawal/rice-xai-paddy.git
cd rice-xai-paddy
git log --oneline -1          # note the commit you are checking
pip install -r requirements-analysis.txt
```

## Step 2. Check the files

```bash
python scripts/verify_results.py --files
```

This hashes all 477 files in `results_r2/` and compares them with `results_r2/SHA256SUMS.txt`. The first line of the output should read `477 of 477 files match SHA256SUMS.txt`.

**How the repository relates to the Kaggle output.** The Kaggle run produced `results_r2_all.zip` with 470 files. Its SHA-256 is in `evidence/kaggle_run/results_r2_all.zip.sha256`, and each file's SHA-256 is in `evidence/kaggle_run/results_r2_all_contents.sha256`.

- **466 files** are byte-identical to the zip.
- **4 image files** are stored differently because they were too large for the web upload. None of them is used by any number in the paper.
  - `figures/figS1_near_duplicate_examples.png` and `gradcam_checks/figGC1_true_vs_other_class.png` are stored as lossless strips in `*_parts/` folders. `python scripts/join_parts.py` puts them back together pixel for pixel.
  - `manual_audit/audit1_near_duplicate_sample.pdf` and `audit2_conflicting_label_pairs.pdf` have their photos recompressed as JPEG. They have the same pages and the same layout.

## Step 3. Check every number against the paper

```bash
python scripts/verify_results.py
```

This recomputes the reported numbers from the raw result files. It does not read them from a summary. It then compares each value with `evidence/expected_results.json`, which lists the values printed in the manuscript and where they appear. There are three groups of checks:

- **A. Dataset and split.** Image counts, exact duplicates, the 75/10/15 split, near-duplicate pairs and groups, the 107 conflicting-label pairs, the 57 blast/downy mildew pairs and the 18 mixed-label groups. It also checks that **no near-duplicate group and no identical image falls in more than one partition**, which is the leakage control the paper relies on.
- **B. Training results.** Table 5 (seven models), Table 9 (every arm and every seed), Table 10 (arm against random removal), Table 12 (top five Top Losses images), Table 13 (conflicting-label share) and the Grad-CAM medians of Section 4.7.
- **C. Claims of the manuscript.** For example: Xception and ResNet50 are the top two and not significantly different; TL-50 and TL-200 score below the baseline in every seed; no removal arm beats random removal.

Expected last lines:

```
129 passed, 0 failed
RESULT: ALL CHECKS PASSED
```

## Step 4. Rebuild the tables and figures

```bash
python scripts/make_paper_tables.py results_r2 paper_tables      # Tables 4-7 and 9-13
python scripts/make_paper_figures.py results_r2 paper_figures    # Figures 4, 5, 6, 8, 9 and 10
python scripts/r2_offline_stats.py .                             # Table 8b and conflicting-label counts
```

Open `paper_tables/paper_tables.md` next to the manuscript and compare. The table "Where each result of the manuscript comes from" in [`README_R2.md`](README_R2.md) gives the source file for every table and figure. Figure 7 shows training photographs, so it is built on Kaggle with `scripts/make_figure7_removed_images.py`.

## Step 5. Check where the result files came from

All of this is in [`evidence/kaggle_run/`](evidence/kaggle_run/):

| File | What it shows |
|---|---|
| `Rice_XAI_R2_Experiments_executed.ipynb` | The notebook exactly as it ran on Kaggle, with its printed outputs. Its code cells are identical to `Rice_XAI_R2_Experiments.ipynb` in the root of this repository. |
| `kaggle_run_log.txt` | Kaggle's full log of that run: 90 training runs (55 removal runs and 35 model runs), no missing runs, about 9.7 hours on one Tesla T4. The log ends with the writing of `results_r2_all.zip`. |
| `results_r2_all.zip.sha256`, `.md5` | Hashes of the zip from that run |
| `results_r2_all_contents.sha256` | Hash of each of the 470 files inside that zip |

The software versions are recorded in `results_r2/run_summary_r2.json` under `env`: Python 3.13, PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.30 and a Tesla T4. The training settings are under `config`.

If you can get the Kaggle output zip itself, check it in one step:

```bash
python scripts/verify_results.py --zip results_r2_all.zip
```

For the original run, this prints `zip SHA-256 matches the original run` and `470 of 470 files identical to the original run`.

## Step 6. Rerun everything on Kaggle

1. Kaggle → Create → New Notebook → File → Import Notebook → `Rice_XAI_R2_Experiments.ipynb` from this repository.
2. Add Input → Competitions → *Paddy Doctor: Paddy Disease Classification*. You must accept the competition rules once. Settings: Accelerator **GPU T4 x1**, Internet **on**.
3. Click **Save Version → Save & Run All (Commit)**. The run continues on Kaggle's servers after you close the browser. It takes about 10 hours. Do not use Run All in the interactive editor.
4. If the last cell lists missing runs (the notebook stops starting new runs after 11 hours), add the notebook's own output as an input and commit again. Finished runs are reused, and only the missing ones are trained.
5. Download `results_r2_all.zip` from the Output tab and check it:

```bash
mkdir my_rerun && cd my_rerun && unzip ../results_r2_all.zip && cd ..
python scripts/verify_results.py --rerun my_rerun/results_r2
```

**What to expect.** The seeds are fixed: split seed 42, training seeds 42 to 46.

- **A (dataset and split)** involves no training, so it must match exactly.
- **B (training results)** varies slightly. Mixed-precision GPU training is not bit-identical between runs or GPU types, so mean accuracies are compared with a tolerance: the larger of 0.5 percentage points and the model's standard deviation across seeds in the paper, and 0.6 points for the removal arms. Per-seed counts and p-values are listed in the published files but are not compared in this mode.
- **C (claims)** should hold. A claim that depends on small per-seed differences can occasionally flip in a rerun. If that happens, report the numbers you get. The paper's conclusions rest on the across-seed comparisons.

A quick smoke test of the pipeline takes about 15 minutes: set `QUICK_TEST = True` in the first cell. Its results go to `results_r2_QUICKTEST/` and are not meant to match the paper.

---

## The chain of evidence in one picture

```
Kaggle competition data (10,407 images)
        │  Rice_XAI_R2_Experiments.ipynb  (= evidence/kaggle_run/..._executed.ipynb, same code)
        ▼
Kaggle run, Tesla T4, 90 runs, log in evidence/kaggle_run/kaggle_run_log.txt
        │  results_r2_all.zip  (SHA-256 in evidence/kaggle_run/results_r2_all.zip.sha256)
        ▼
results_r2/  (466 files byte-identical; 4 images stored as strips or recompressed; SHA256SUMS.txt)
        │  scripts/verify_results.py, make_paper_tables.py, make_paper_figures.py
        ▼
Numbers, tables and figures of the manuscript  (evidence/expected_results.json)
```

The Revision 1 files (`results/`, `results_image_level_split/` and the two older notebooks) are unchanged from commit `dbc4474`. Table 8 and Table 8b still use them.
