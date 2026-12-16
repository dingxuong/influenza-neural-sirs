# Reconstruction gains and environmental attribution

These files support numerical checks of the fitted models and redraw selected figures. They contain derived summaries of the Hong Kong surveillance analysis. Rebuilding the fits from observations also requires the historical inputs, training configuration and model artifacts. See the [data guide](../data/README.md) and [original workflows](../docs/WORKFLOWS.md).

## Run from the repository root

```bash
python revision/verify.py
python revision/plot.py --output redrawn_figures
```

The first command uses only the Python standard library. Compare its output with [expected.txt](expected.txt). Run without optimisation so that Python evaluates the assertions. The second command requires NumPy, pandas and Matplotlib 3.10 or later. See the [numerical environment](../environment/requirements-core.txt). It writes seven PDFs and uses DejaVu Sans if Arial is unavailable. Fonts and graphics libraries can affect rendering.

## Reading the comparisons

E and C denote segmented in-sample R² for the environmental model and the matched calendar control, respectively. Within each analysis, the absolute gain is mean E minus mean C. The relative gain is 100 times this difference divided by mean C. Calculations use unrounded values. Each comparison uses the same surveillance record. Counts across settings describe sensitivity to the choices examined.

| Location | Files in `results/` | Design |
| --- | --- | --- |
| Table 2 | table2.csv | Three paired fits per type. The figure2 column is the illustrative fit. The two final columns count reordered scores at least as high as the aligned score out of 50 each. |
| Figure 7 and Table S22 | grouped_detail.csv, grouped_summary.csv | Seven variables, with all available lags grouped by variable. Shares are fractions of the total grouped attribution within each model. Ranks start at one. |
| Figure 8 and Table S23 | windows309.csv, windows305.csv | Five paired fits per history length L. The original 309 weeks use L = 2, 3, 4. The common 305 weeks use L = 2, 4, 6, 8 with segment dates counted from the new start. |
| Figure S17 and Table S20 | grid.csv | 63 settings with one paired initialisation each, on 309 weeks. Infectious duration of 2, 3 or 4 days × immunity of 90, 180 or 365 days × observation scale of 0.80, 1.10, 1.40, 1.62, 1.90, 2.20 or 2.70. |
| Table S21 | repeats.csv | Three paired fits at each of four settings at scale 1.62. This series has its own reference. Keep it separate from the main fits in Table 2. |
| Figure S18 | grouped_detail.csv, background.csv | Grouped shares for H3 and B and surface correlations with the illustrative fit at each of 309 background weeks. The fixed flag identifies the background in the original comparison. |
| Figure S19 | ale.csv, single_direction.csv | Last minus first centred ALE bin. For each of the 84 type–variable–lag combinations at lags 1–4 the summary uses the sign of the median across the three main fits. The figure displays the percentage with positive sign. Only histories including a lag contribute. |
| Figure S20 and Table S24 | four_week.csv | original309 fits all weeks. crop309 scores the same fits over the last 305 weeks. aligned refits those weeks retaining internal dates. reset refits from a new segment origin. |
| Figure S22 | original_pairs.csv | First-order ALE differences for H3 UV and absolute humidity at lag one and B temperature and ozone at lag two. The plot scales these differences by 1,000. |

The run labels formal0–formal2 identify the main fits. g01–g63 index the settings in grid.csv. L labels encode history length and initialisation on 305 weeks. keep labels identify refits retaining internal dates. short labels identify two- and three-week fits on 309 weeks. cpu1–cpu4 are additional reference fits. These analyses overlap in the underlying data and some initialisation labels.

The scripts check arithmetic, counts and plots from fitted summaries. They do not run the sensitivity refits or recompute Shapley values from checkpoints. Figure S21 uses observed weekly values and is outside the supplied plot set.
