# Manual check of the near-duplicate grouping

Answers of the manual check reported in Section 3.2 of the manuscript. One author inspected the two sheets in `results_r2/manual_audit/` and judged, for each pair, whether the two photographs show the same plants in the same scene. Changes of colour, brightness, zoom or framing did not count as a difference.

| File | Pairs | Result |
|---|---|---|
| `manual_check_sampled_pairs.csv` | 25 randomly drawn linked pairs at each Hamming distance 1 to 4, labels hidden | 95 of 100 same scene (24, 24, 24, 23 at distances 1, 2, 3, 4) |
| `manual_check_conflicting_pairs.csv` | all 107 linked pairs whose two images carry different labels | 49 of 107 same scene |

Of the 58 conflicting pairs judged to show different plants, 46 are blast/downy mildew pairs. 62 of the 86 images in conflicting pairs belong to at least one pair judged to show the same scene.

The check had one rater, so no agreement statistic is reported. The photographs of every pair are in the inspection sheets, so anyone can repeat the check and compare.
