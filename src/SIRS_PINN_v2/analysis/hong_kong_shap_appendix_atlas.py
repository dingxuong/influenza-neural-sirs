"""Build a complete, evidence-bounded appendix atlas for frozen Hong Kong weather SHAP.

The atlas deliberately provides every weather-lag term's one-dimensional SHAP
association display (28 terms x 3 strains) and complete numeric correlation
catalogues. Two-variable conditional fitted-beta surfaces are restricted to all
six pairs among each strain's four globally strongest terms, because rendering
all 378 pairs per strain would mainly evaluate unsupported weather combinations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError,
    load_beta_interpretation_inputs,
    verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.analysis.hong_kong_beta_shap import _load_model
from SIRS_PINN_v2.analysis.hong_kong_beta_shap_extended import (
    FEATURES, LAGS, STRAINS, _hash, _label, _load_base, _surface,
)
from SIRS_PINN_v2.analysis.hong_kong_shap_extended_review_figures import (
    _draw_beta_terrain, _format_surface_colorbar, _pretty_label,
    _surface_axis_limits, _surface_support_mask,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


class ShapAppendixAtlasError(RuntimeError):
    """Raised when an atlas would weaken the interpretation contract."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): {"sha256": _hash(path), "size_bytes": path.stat().st_size}
        for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SUCCESS.json"
    }


def _assert_source_policy(manifest: Mapping[str, Any], handoff: Path) -> None:
    required_false = ("incidence_used_as_predictor", "future_or_holdout_incidence_allowed",
                      "forecast_claim_authorized", "causal_claim_authorized")
    if any(manifest.get(key) is not False for key in required_false):
        raise ShapAppendixAtlasError("source SHAP claim boundary failed")
    if Path(str(manifest.get("source_handoff"))).resolve() != handoff.resolve():
        raise ShapAppendixAtlasError("source SHAP handoff mismatch")


def _all_term_records(flat_shap: np.ndarray, flat_weather: np.ndarray, dates: np.ndarray,
                      strain: str, strain_index: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Persist all dependence points and each focal term's SHAP-correlation partner."""
    mean_abs = np.mean(np.abs(flat_shap[:, strain_index]), axis=0)
    order = np.argsort(-mean_abs)
    total = float(mean_abs.sum())
    ranking: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    shap_matrix = flat_shap[:, strain_index]
    for rank, index in enumerate(order, start=1):
        feature, lag, label = _label(int(index))
        correlations = np.full(shap_matrix.shape[1], -np.inf, dtype=float)
        for partner in range(shap_matrix.shape[1]):
            if partner != index:
                correlations[partner] = abs(float(np.corrcoef(shap_matrix[:, index], shap_matrix[:, partner])[0, 1]))
        partner = int(np.argmax(correlations))
        if not np.isfinite(correlations[partner]):
            raise ShapAppendixAtlasError("a dependence partner could not be determined")
        p_feature, p_lag, p_label = _label(partner)
        ranking.append({
            "strain": strain, "rank": rank, "flat_index": int(index), "feature": feature, "lag_week": lag,
            "label": label, "mean_abs_shap": float(mean_abs[index]),
            "mean_signed_shap": float(np.mean(shap_matrix[:, index])),
            "global_share": float(mean_abs[index] / total) if total else 0.0,
            "partner_flat_index": partner, "partner_label": p_label,
            "partner_abs_shap_corr": float(correlations[partner]),
        })
        for week, date in enumerate(dates):
            points.append({
                "strain": strain, "date": str(date), "focal_flat_index": int(index), "focal_label": label,
                "focal_feature": feature, "focal_lag_week": lag,
                "focal_weather_value": float(flat_weather[week, index]),
                "focal_shap": float(shap_matrix[week, index]),
                "partner_flat_index": partner, "partner_label": p_label,
                "partner_feature": p_feature, "partner_lag_week": p_lag,
                "partner_weather_value": float(flat_weather[week, partner]),
                "partner_abs_shap_corr": float(correlations[partner]),
            })
    return ranking, points


def _matrix_long(*, strain: str, matrix: np.ndarray, matrix_kind: str) -> list[dict[str, Any]]:
    labels = [_label(index)[2] for index in range(len(FEATURES) * len(LAGS))]
    rows: list[dict[str, Any]] = []
    for i, first in enumerate(labels):
        for j, second in enumerate(labels):
            rows.append({"strain": strain, "matrix_kind": matrix_kind, "first_label": first,
                         "second_label": second, "pearson_r": float(matrix[i, j])})
    return rows


def _top_four_pairs(ranking: pd.DataFrame, strain: str) -> list[tuple[int, int, int, str, str]]:
    top = ranking[ranking["strain"] == strain].sort_values("rank").head(4)
    if len(top) != 4 or top["rank"].tolist() != [1, 2, 3, 4]:
        raise ShapAppendixAtlasError(f"missing complete top-four terms for {strain}")
    records = list(top.itertuples(index=False))
    pairs: list[tuple[int, int, int, str, str]] = []
    rank = 1
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            pairs.append((rank, int(records[i].flat_index), int(records[j].flat_index), str(records[i].label), str(records[j].label)))
            rank += 1
    return pairs


def _save_vector(fig: plt.Figure, root: Path, stem: str) -> list[str]:
    svg = root / f"{stem}.svg"
    pdf = root / f"{stem}.pdf"
    png = root / f"{stem}.png"
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [svg.name, pdf.name, png.name]


def _save_surface_open(fig: plt.Figure, root: Path, stem: str) -> list[str]:
    svg = root / f"{stem}.svg"
    pdf = root / f"{stem}.pdf"
    png = root / f"{stem}.png"
    tiff = root / f"{stem}.tiff"
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(tiff, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [svg.name, pdf.name, png.name, tiff.name]

def _plot_dependence(frame: pd.DataFrame, root: Path) -> list[str]:
    strain = str(frame["strain"].iloc[0]); focal = str(frame["focal_label"].iloc[0])
    partner = str(frame["partner_label"].iloc[0])
    if len(frame) != 309 or frame["date"].nunique() != 309 or frame["partner_label"].nunique() != 1:
        raise ShapAppendixAtlasError("dependence frame is not a complete single-term weekly record")
    fig, ax = plt.subplots(figsize=(5.15, 3.46))
    fig.subplots_adjust(left=0.15, right=0.82, top=0.88, bottom=0.17)
    scatter = ax.scatter(frame["focal_weather_value"], frame["focal_shap"], c=frame["partner_weather_value"],
                         cmap="viridis", s=17.5, alpha=0.78, linewidths=0.0, rasterized=True)
    ax.axhline(0.0, color="#262626", lw=0.8, zorder=0)
    ax.grid(axis="y", color="#DDDDDD", lw=0.55, alpha=0.9)
    ax.set_xlabel(f"{_pretty_label(focal)} value (standardized)", fontsize=7.45)
    ax.set_ylabel("SHAP attribution for fitted beta (dBeta)", fontsize=7.45)
    ax.set_title(f"{strain} | SHAP dependence: {_pretty_label(focal)}", fontsize=8.45, fontweight="bold", pad=8)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.025, fraction=0.055)
    cbar.ax.tick_params(labelsize=6.3, length=2)
    cbar.set_label(f"Co-attribution partner: {_pretty_label(partner)}", fontsize=6.7, labelpad=4)
    stem = f"dependence_{strain}_{focal.replace('_mean', '').replace(':', '_').replace('-', '')}"
    return _save_vector(fig, root, stem)


def _plot_matrix(matrix: np.ndarray, root: Path, strain: str, kind: str) -> list[str]:
    labels = [_pretty_label(_label(index)[2]) for index in range(matrix.shape[0])]
    fig, ax = plt.subplots(figsize=(7.25, 6.25))
    fig.subplots_adjust(left=0.22, right=0.82, top=0.90, bottom=0.19)
    image = ax.imshow(matrix, vmin=-1.0, vmax=1.0, cmap="RdBu_r", interpolation="nearest")
    ax.set_xticks(range(len(labels)), labels, rotation=58, ha="right", fontsize=5.1)
    ax.set_yticks(range(len(labels)), labels, fontsize=5.1)
    title = "weather-value correlation" if kind == "weather_value" else "SHAP co-attribution correlation"
    ax.set_title(f"{strain} | Full {title} matrix", fontsize=8.2, fontweight="bold", pad=8)
    cbar = fig.colorbar(image, ax=ax, pad=0.025, fraction=0.052)
    cbar.ax.tick_params(labelsize=6.2, length=2)
    cbar.set_label("Pearson r", fontsize=6.8, labelpad=4)
    return _save_vector(fig, root, f"matrix_{kind}_{strain}")


def _plot_surface(*, strain: str, first_label: str, second_label: str, grid_first: np.ndarray,
                  grid_second: np.ndarray, beta: np.ndarray, observed: pd.DataFrame, root: Path,
                  pair_rank: int) -> tuple[list[str], dict[str, Any]]:
    support = _surface_support_mask(observed["first_value"].to_numpy(), observed["second_value"].to_numpy(),
                                    grid_first, grid_second)
    inside = observed.loc[support]
    if len(inside) == 0:
        raise ShapAppendixAtlasError("surface pair has no observed joint support")
    fig, ax = plt.subplots(figsize=(5.15, 3.92))
    fig.subplots_adjust(left=0.155, right=0.82, top=0.88, bottom=0.16)
    mesh, _contours, contour_fmt = _draw_beta_terrain(ax, grid_first=grid_first, grid_second=grid_second, beta=beta)
    ax.scatter(inside["first_value"], inside["second_value"], s=8.0, color="#17212B", alpha=0.28,
               linewidths=0.0, rasterized=True, zorder=3)
    ax.set_xlim(*_surface_axis_limits(grid_first)); ax.set_ylim(*_surface_axis_limits(grid_second))
    ax.set_xlabel(f"{_pretty_label(first_label)} value (standardized)", fontsize=7.45)
    ax.set_ylabel(f"{_pretty_label(second_label)} value (standardized)", fontsize=7.45)
    ax.set_title(f"{strain} | Conditional fitted-beta response", fontsize=8.5, fontweight="bold", pad=8)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.025, fraction=0.055)
    _format_surface_colorbar(cbar, contour_fmt)
    cbar.set_label("Fitted beta", fontsize=6.9, labelpad=4)
    stem = f"conditional_surface_{strain}_p{pair_rank:02d}_{first_label.replace('_mean', '').replace(':', '_')}_{second_label.replace('_mean', '').replace(':', '_')}"
    audit = {
        "strain": strain, "pair_rank": int(pair_rank), "first_label": first_label, "second_label": second_label,
        "grid_first_min": float(np.min(grid_first)), "grid_first_max": float(np.max(grid_first)),
        "grid_second_min": float(np.min(grid_second)), "grid_second_max": float(np.max(grid_second)),
        "observed_week_count": int(len(observed)), "observed_week_count_in_support": int(support.sum()),
        "observed_week_count_outside_support": int((~support).sum()), "observed_support_fraction": float(support.mean()),
        "display_domain": "pre-evaluated marginal 5th-95th percentile grid support",
    }
    return _save_surface_open(fig, root, stem), audit


def _readme(root: Path) -> None:
    root.joinpath("README.md").write_text("""# Hong Kong full weather-SHAP appendix atlas

## Scope

This immutable package audits the frozen 309-week Hong Kong pre-2020 model (2014-02-01 to 2019-12-28). It contains **all 28 weather-lag terms for each of H1, H3 and B** as individual SHAP dependence panels, plus complete 28 x 28 numerical SHAP co-attribution and weather-value correlation catalogues.

## Why the surface collection is deliberately screened

There are 28 choose 2 = 378 weather-lag pairs per strain (1,134 across three strains). Rendering all of them as fixed-context response surfaces would produce many combinations with poor empirical support and would make visual extrapolation look like evidence. Instead, the atlas includes all six pairs among the four highest mean-|SHAP| terms for each strain (18 panels total). This selection rule is fixed before examining the surface shapes and is recorded in `surface_pair_catalog.csv`.

Every surface evaluates the frozen model only on the **marginal 5th–95th percentile grid** used to construct it. Axes and dots are clipped to that domain; `conditional_surface_support_audit.csv` records the excluded tail weeks. These panels are conditional fitted-model responses, not interventions, causal effects or evidence that two factors biologically interact.

## Files

- `figures/dependence_*`: 84 individual all-term SHAP association panels (SVG, PDF, PNG).
- `figures/matrix_*`: complete signed correlation heatmaps (SVG, PDF, PNG). Exact values are in CSV, rather than unreadable 28 x 28 annotations.
- `figures/conditional_surface_*`: 18 support-aware conditional fitted-beta panels (SVG, PDF, PNG, 600-dpi TIFF).
- `global_ranking_all.csv`, `dependence_points_all.csv`: full global and point-level attribution source data.
- `shap_coattribution_matrix_long.csv`, `weather_value_correlation_matrix_long.csv`: complete 28 x 28 long-form matrices.
- `surface_pair_catalog.csv`, `conditional_surface_catalog.csv`, `conditional_surface_support_audit.csv`: selection rule, surface source data and support diagnostics.

## Interpretation boundary

Observed incidence is not a model/SHAP predictor, future or holdout incidence is not allowed, and this artifact authorizes neither forecasting nor causal claims. Use wording such as **fitted-model attribution**, **association**, **co-attribution** and **conditional fitted-model response**.
""", encoding="utf-8")


def build_shap_appendix_atlas(*, run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path,
                              handoff_dir: str | Path, shap_dir: str | Path, output_dir: str | Path,
                              surface_grid_size: int = 21) -> Path:
    if not 5 <= int(surface_grid_size) <= 31:
        raise ShapAppendixAtlasError("surface grid size must be between 5 and 31")
    handoff = Path(handoff_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    source_shap = Path(shap_dir).resolve(strict=True)
    values, dates, manifest = _load_base(source_shap, handoff)
    _assert_source_policy(manifest, handoff)
    if tuple(dates.tolist()) != tuple(np.asarray(inputs.dates, dtype=str).tolist()):
        raise ShapAppendixAtlasError("SHAP dates do not align to the frozen interpretation inputs")
    root = Path(output_dir).resolve()
    if root.exists():
        raise ShapAppendixAtlasError(f"refusing to overwrite appendix atlas directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    figures = root / "figures"; figures.mkdir()
    try:
        flat_weather = np.asarray(inputs.weather, dtype=float).reshape(len(inputs.weather), -1)
        flat_shap = np.asarray(values, dtype=float).reshape(len(values), len(STRAINS), -1)
        if flat_weather.shape != (309, 28) or flat_shap.shape != (309, 3, 28):
            raise ShapAppendixAtlasError("unexpected frozen weather/SHAP representation")
        rankings: list[dict[str, Any]] = []; point_rows: list[dict[str, Any]] = []
        figures_written: list[str] = []; shap_matrix_rows: list[dict[str, Any]] = []; weather_matrix_rows: list[dict[str, Any]] = []
        for si, strain in enumerate(STRAINS):
            rank_rows, dependence_rows = _all_term_records(flat_shap, flat_weather, dates, strain, si)
            rankings.extend(rank_rows); point_rows.extend(dependence_rows)
            dependence_frame = pd.DataFrame(dependence_rows)
            for label in pd.DataFrame(rank_rows).sort_values("rank")["label"]:
                figures_written.extend(_plot_dependence(dependence_frame[dependence_frame["focal_label"] == label].copy(), figures))
            shap_corr = np.corrcoef(flat_shap[:, si].T)
            weather_corr = np.corrcoef(flat_weather.T)
            if not (np.isfinite(shap_corr).all() and np.isfinite(weather_corr).all()):
                raise ShapAppendixAtlasError("correlation matrix contains non-finite values")
            shap_matrix_rows.extend(_matrix_long(strain=strain, matrix=shap_corr, matrix_kind="shap_coattribution"))
            weather_matrix_rows.extend(_matrix_long(strain=strain, matrix=weather_corr, matrix_kind="weather_value"))
            figures_written.extend(_plot_matrix(shap_corr, figures, strain, "shap_coattribution"))
            figures_written.extend(_plot_matrix(weather_corr, figures, strain, "weather_value"))

        ranking_frame = pd.DataFrame(rankings)
        model, _checkpoint = _load_model(inputs.source_run)
        surface_rows: list[dict[str, Any]] = []; surface_audits: list[dict[str, Any]] = []; pair_rows: list[dict[str, Any]] = []
        all_points = pd.DataFrame(point_rows)
        for si, strain in enumerate(STRAINS):
            peak_target = int(np.argmax(inputs.beta[:, si]))
            for pair_rank, first_idx, second_idx, first_label, second_label in _top_four_pairs(ranking_frame, strain):
                grid_first, grid_second, beta, nonadd = _surface(model, inputs.weather, peak_target, si, first_idx, second_idx, int(surface_grid_size))
                observed_first = all_points[(all_points["strain"] == strain) & (all_points["focal_label"] == first_label)][["date", "focal_weather_value"]].rename(columns={"focal_weather_value": "first_value"})
                observed_second = all_points[(all_points["strain"] == strain) & (all_points["focal_label"] == second_label)][["date", "focal_weather_value"]].rename(columns={"focal_weather_value": "second_value"})
                observed = observed_first.merge(observed_second, on="date", how="inner", validate="one_to_one")
                exported, audit = _plot_surface(strain=strain, first_label=first_label, second_label=second_label,
                                                 grid_first=grid_first, grid_second=grid_second, beta=beta,
                                                 observed=observed, root=figures, pair_rank=pair_rank)
                figures_written.extend(exported); surface_audits.append(audit)
                support = _surface_support_mask(observed["first_value"].to_numpy(), observed["second_value"].to_numpy(), grid_first, grid_second)
                pair_rows.append({
                    "strain": strain, "pair_rank": pair_rank, "first_flat_index": first_idx, "second_flat_index": second_idx,
                    "first_label": first_label, "second_label": second_label, "selection_rule": "all unordered pairs among mean-|SHAP| ranks 1-4",
                    "target_week_index": peak_target, "target_week_date": str(dates[peak_target]),
                    "mean_abs_fixed_context_nonadditivity": float(np.mean(np.abs(nonadd))),
                    "conditional_beta_range": float(np.max(beta) - np.min(beta)),
                    "observed_support_fraction": float(support.mean()),
                })
                for i in range(len(grid_first)):
                    for j in range(len(grid_second)):
                        surface_rows.append({"strain": strain, "pair_rank": pair_rank, "first_label": first_label, "second_label": second_label,
                                             "grid_first": float(grid_first[i]), "grid_second": float(grid_second[j]),
                                             "conditional_beta": float(beta[i, j]), "fixed_context_nonadditivity": float(nonadd[i, j])})

        ranking_frame.to_csv(root / "global_ranking_all.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(point_rows).to_csv(root / "dependence_points_all.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(shap_matrix_rows).to_csv(root / "shap_coattribution_matrix_long.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(weather_matrix_rows).to_csv(root / "weather_value_correlation_matrix_long.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(pair_rows).to_csv(root / "surface_pair_catalog.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(surface_rows).to_csv(root / "conditional_surface_catalog.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(surface_audits).to_csv(root / "conditional_surface_support_audit.csv", index=False, encoding="utf-8", lineterminator="\n")
        _readme(root)
        artifact_manifest = {
            "schema": "hong_kong_weather_shap_appendix_atlas/v1", "created_at_utc": _utc(),
            "scope": "frozen 309-week Hong Kong pre-2020 fitted-model weather SHAP appendix atlas",
            "n_weeks": 309, "all_weather_lag_terms_per_strain": 28, "strains": list(STRAINS),
            "all_term_dependence_figure_count": 84, "full_matrix_figure_count": 6,
            "conditional_surface_figure_count": 18, "surface_pair_selection": "all unordered pairs among per-strain mean-|SHAP| ranks 1-4",
            "surface_grid": "marginal 5th-95th percentile per term; axes/dots clipped to evaluated support",
            "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
            "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "interpretation": "Fitted-model SHAP association/co-attribution and fixed-context conditional response only; not causal interaction, intervention effect or forecast validation.",
            "source_artifacts": {"shap": {"path": str(source_shap), "sha256": _hash(source_shap / "SUCCESS.json")},
                                 "handoff": {"path": str(handoff), "sha256": _hash(handoff / "beta_interpretation_handoff.json")},
                                 "run": {"path": str(inputs.source_run)}},
            "figures": [f"figures/{name}" for name in figures_written],
            "source_data": ["global_ranking_all.csv", "dependence_points_all.csv", "shap_coattribution_matrix_long.csv",
                            "weather_value_correlation_matrix_long.csv", "surface_pair_catalog.csv",
                            "conditional_surface_catalog.csv", "conditional_surface_support_audit.csv"],
        }
        _json(root / "manifest.json", artifact_manifest)
        _json(root / "SUCCESS.json", {"schema": "hong_kong_weather_shap_appendix_atlas_success/v1", "status": "success",
                                       "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": _inventory(root)})
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--diagnostics-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--handoff-dir", type=Path, required=True)
    parser.add_argument("--shap-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--surface-grid-size", type=int, default=21)
    args = parser.parse_args()
    out = build_shap_appendix_atlas(**vars(args))
    print(f"Hong Kong full weather-SHAP appendix atlas completed: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
