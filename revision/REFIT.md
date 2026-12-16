# Refitting the paired sensitivity analyses

Run the commands below from the repository root. Use a separate output directory for every fit. Keep provider data, intermediate files and weights local. The study-period route uses [five provider CSV files](../data/README.md). It needs no observations after December 2019 and no prior model weights for the new sensitivity fits.

The local check used Python 3.12.14, PyTorch 2.14.0, NumPy 2.5.3, pandas 3.0.5 and SciPy 1.18.1, on CPU with one thread per fit. Plotting used Matplotlib 3.11.1. The original training environment in the repository applies to the earlier study runs. Numerical optimisation can vary across libraries and machines. Use the recorded package versions when available. The scripts rely on the source files in this repository.

## Build and check a pair

Replace the input directory with the directory containing the five CSVs. The example uses a fresh output directory outside the repository.

```bash
D=../refit-demo
mkdir -p "$D"
python revision/prepare.py ../provider "$D/study.npz"
python revision/refit.py "$D/study.npz" "$D/E" --arm E --cell 1 --seed 0
python revision/refit.py "$D/study.npz" "$D/C" --arm C --cell 1 --seed 0
python revision/explain.py "$D/study.npz" "$D/E" "$D/attribution"
python revision/check_fit.py "$D/study.npz" "$D/E" "$D/C" --explanation "$D/attribution"
```

The input check compares two SHA-256 digests of contiguous float64 arrays with the values in refit.json. The environmental array has shape 309 × 4 × 7. The unsmoothed outcome array has shape 309 × 3. The calendar.csv file holds four date-only Fourier terms per target week. The reader checks them against the annual and semiannual sine and cosine terms computed from those dates. Keeping the original values avoids numerical changes from platform-specific trigonometry.

E receives weather, air quality and calendar inputs. C uses the parameter-matched calendar model. Training uses up to 1,200 epochs, patience 350 and the best reconstruction checkpoint. The score check recomputes segmented R² for each type. The default tolerance is 1e−9. If a check fails, inspect the input digests, environment, loss trajectory and selected epoch before interpreting any difference. Each run saves configuration, metrics, model weights, fitted values and weekly transmission rates.

## Design and run identifiers

Use the same design, length, cell and seed for both arms. The rows below overlap. For example the four-week fit on the original 309 weeks at seed 0 is grid cell 1.

| Comparison | Additional arguments |
| --- | --- |
| 63 parameter settings | `--design grid --cell N --seed 0` for N from 1 to 63, indexed by results/grid.csv. Only the cell number, durations and scale define the setting. The trainer does not read the archived scores as targets. |
| Table S21 | Cells 1–4 with seeds 0, 1, 2. The example with two days of infectiousness and 365 days of immunity is cell 2. |
| 309 weeks | `--design short --length L --seed S` for L in 2, 3, 4 and S from 0 to 4. |
| 305 weeks, restarted segments | `--design reset --length L --seed S` for L in 2, 4, 6, 8 and S from 0 to 4. |
| 305 weeks, original internal dates | `--design aligned --length 4 --seed S` for S from 0 to 4. The initial segment is shortened to 22 weeks. |
| Rescoring | For each four-week 309-week fit, omit the first four targets and fitted values and recompute R² over the remaining 305 weeks. No new fit is involved. |

For reset and aligned, the 305 targets begin on 1 March 2014. Both use the common standardisation of the original study and calendar terms for the corresponding dates. The original three Table 2 fits are a separate series. Do not substitute sensitivity cell 1 for them.

## Attribution and conditional surfaces

The environmental fit directory is the second argument of explain.py. The script holds each target week's calendar terms fixed. It evaluates all 128 subsets of seven lag groups on 32 background histories, checks additivity and reports grouped attribution. It also calculates expected gradients with 64 draws per target week and first-order accumulated local effects with ten quantile bins.

For grid surfaces, add `--reference "$D/E"` to a call for another environmental fit using identical dates and histories. The reference should be the grid cell 1 environmental fit. The fixed background is the week of maximum reference rate for each type. Add `--all-backgrounds` to repeat the comparison over all background weeks. Correlations use the observed pairs within the two marginal 5th–95th percentile intervals.

The original study's environmental checkpoint.pt can also be supplied in place of a fit directory. For the original Figure S18 comparison, use the three original Table 2 environmental checkpoints in turn and the Figure 2 illustrative checkpoint as reference. Those weights are separate from this repository. The numerical summaries used by plot.py are already included.

## Optional Figure S21

Generate the reset and aligned pairs for the four-week window with all five seeds. This is 20 fits. The shell example uses a fresh output directory.

```bash
for mode in reset aligned; do
  for seed in 0 1 2 3 4; do
    for arm in E C; do
      python revision/refit.py "$D/study.npz" "$D/${mode}_${seed}_${arm}" --design "$mode" --length 4 --seed "$seed" --arm "$arm" || exit 1
    done
  done
done
python revision/peak.py "$D/study.npz" "$D" "$D/Figure_S21.pdf"
```

The plot uses locally rebuilt B observations from 2 December 2017 through 31 March 2018. All 305 weeks contribute to the scores.

## Verification scope

The provider data reproduced the hashes for both study arrays. The local check repeated five pairs from initialisation at seed 0, covering grid cells 1 and 2, the four-week reset and aligned comparisons, and two weeks of history on 309 weeks. All ten runs selected the archived epoch and reproduced the fitted trajectories and scores. A separate forward calculation with 216 archived models used the rebuilt study inputs. Agreement from archived models checks the forward calculation only. The full set of 216 fits was not trained again.
