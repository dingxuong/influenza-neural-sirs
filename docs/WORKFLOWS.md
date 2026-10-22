# Workflows

Use `scripts/train.py` for the primary model and `scripts/preprocess.py` for local source data. All other public tasks use:

```text
python scripts/analyse.py TASK --help
python scripts/analyse.py TASK --show-command [analysis arguments]
```

Task arguments are passed unchanged to the corresponding numerical implementation. Output paths and data paths are supplied explicitly; the wrapper does not supply hidden experimental defaults.

| Task | Purpose |
| --- | --- |
| compare-weather | Weather, calendar, linear-map and temporal-reordering controls |
| compare-pooling | Calendar and uniform-pooling baselines |
| compare-rates | Time splines and week-specific scores |
| diagnostics | Post-fit reconstruction and solver diagnostics |
| interpretation-inputs | Validate and record inputs for frozen-model interpretation |
| attribution | Grouped variable/lag attribution |
| shap | SHAP analysis |
| shap-surfaces | Extended SHAP and paired surfaces |
| ale | First-order ALE |
| surface-atlas | Paired response plots |
| response-summary | SHAP/ALE/surface summary |
| symbolic | Symbolic approximation using PySR |
| verify-symbolic | Check symbolic approximation artifacts |
| integrated-summary | Integrate already-saved reconstruction/interpretation artifacts |
| benchmark-attention | Resumable synthetic representation benchmark |
| benchmark-lag-basis | Synthetic lag-basis benchmark |
| summarize-rates | Aggregate recovery/immunity scenario grids |
| summarize-history | Aggregate history-window sensitivity |
| summarize-seeds | Aggregate initialisation sensitivity |
| summarize-competition | Aggregate homogeneous-competition scenarios |
| summarize-baselines | Aggregate matched baselines |

## Interpretation inputs

Generate reconstruction diagnostics and the interpretation-input record before SHAP/ALE/PySR; inspect each task’s help for the required artifact directories. These stages use saved model artifacts and third-party data that users must obtain separately. The integrated summary also expects already-saved supporting artifacts; it is not an automatic complete figure-rebuild pipeline.

ALE uses within-bin differences, accumulation and observation-frequency centring. Paired surfaces vary two coordinates over their marginal 5th–95th percentile grids, holding the remaining inputs at a fitted-rate peak reference week. SHAP and ALE are not interchangeable outputs.

## Primary configuration and run provenance

The primary configuration is four-week weekly-mean input, seven variables, calendar branch, 12 shooting segments, rho=1.62, gamma=1/3 per day and omega=1/180 per day. The configuration is copied without numerical changes from the author-reviewed primary configuration. Formal three-seed summaries, corrected chronology controls, extended-training comparisons and illustrated fits have distinct run identities; use the configuration and metadata belonging to each comparison.

The `configs/*_protocol.json` and comparator JSON files are analysis specifications, not interchangeable training configuration files. Only the schema accepted by `scripts/train.py` should be passed to its `--config` option.

## Internal compatibility

The implementation package remains `SIRS_PINN_v2`; existing classes, function names, artifact schemas and output names have not been globally renamed. Some internal versioned modules remain because current analysis modules import them. Removed legacy entry points and private audits are archived outside this repository.

## Validation scope

The reorganisation preserves numerical source bytes and checks the retained static import graph. New command wrappers have standard-library tests. This does not replace a full numerical run in the historical CUDA environment or certify that every figure can be rebuilt without separately acquired artifacts.
