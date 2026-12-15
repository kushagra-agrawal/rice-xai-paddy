# Evidence for the Revision 2 results

| File | Content |
|---|---|
| `expected_results.json` | The values reported in the manuscript (dataset counts, Tables 5, 9, 10, 12 and 13, Grad-CAM medians, main claims), with where each appears. `scripts/verify_results.py` checks the result files against them. |
| `kaggle_run/Rice_XAI_R2_Experiments_executed.ipynb` | The notebook as it ran on Kaggle, with outputs. Same code as `Rice_XAI_R2_Experiments.ipynb` in the repository root. |
| `kaggle_run/kaggle_run_log.txt` | Kaggle's log of that run (90 runs, no missing runs, about 9.7 h on a Tesla T4) |
| `kaggle_run/results_r2_all.zip.sha256`, `results_r2_all.zip.md5` | Hashes of the output zip of that run |
| `kaggle_run/results_r2_all_contents.sha256` | SHA-256 of each of the 470 files in that zip |
| `manual_check/` | Answers of the manual check of the near-duplicate grouping (Section 3.2): 100 sampled pairs and the 107 conflicting-label pairs |

How to use them, step by step: [`../REPRODUCE.md`](../REPRODUCE.md).
