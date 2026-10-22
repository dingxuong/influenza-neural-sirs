"""Independent high-quality review plots for the audited extended Hong Kong SHAP artifact.

The module only redraws persisted 309-week attribution artifacts.  It never
replays training, recalculates SHAP values, or admits incidence into an
attribution predictor.  Observed incidence is used solely in predeclared,
display-only peak windows already frozen in the source artifact.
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
import matplotlib.dates as mdates
import matplotlib.patheffects as patheffects
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


STRAINS = ("H1", "H3", "B")
STRAIN_COLORS = {"H1": "#4C78A8", "H3": "#E45756", "B": "#54A24B"}
FEATURE_LABELS = {
    "Temp_mean": "Temperature", "AH_mean": "Absolute humidity", "SO2_mean": "SO2",
    "NO2_mean": "NO2", "RSP_mean": "RSP", "O3_mean": "O3", "UV_Index_mean": "UV index",
}
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
    "legend.frameon": False,
})


class ExtendedReviewFigureError(RuntimeError):
    """Raised when persisted inputs cannot support a safe immutable review plot."""


def _json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise ExtendedReviewFigureError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(document, dict):
        raise ExtendedReviewFigureError(f"JSON document must be an object: {path}")
    return document


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(fig: plt.Figure, root: Path, stem: str) -> list[str]:
    names = [f"{stem}{suffix}" for suffix in (".svg", ".pdf", ".tiff", ".png")]
    fig.savefig(root / names[0], bbox_inches="tight")
    fig.savefig(root / names[1], bbox_inches="tight")
    fig.savefig(root / names[2], dpi=600, bbox_inches="tight")
    fig.savefig(root / names[3], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return names


def _assert_claim_boundary(manifest: Mapping[str, Any], schema: str, source_run: Path | None = None) -> None:
    if manifest.get("schema") != schema:
        raise ExtendedReviewFigureError(f"unexpected source schema: {manifest.get('schema')!r}")
    if source_run is not None and Path(str(manifest.get("source_run"))).resolve() != source_run:
        raise ExtendedReviewFigureError("source run mismatch")
    for key in ("incidence_used_as_predictor", "future_or_holdout_incidence_allowed", "forecast_claim_authorized", "causal_claim_authorized"):
        if manifest.get(key) is not False:
            raise ExtendedReviewFigureError(f"claim boundary violation in source manifest: {key}")


def _pretty_label(label: str) -> str:
    """Turn a stable stored ``feature:Lk`` label into a display-only label."""
    if ":L" not in label:
        raise ExtendedReviewFigureError(f"unexpected feature-lag label: {label}")
    feature, lag = label.rsplit(":L", 1)
    try:
        lag_int = int(lag)
    except ValueError as error:
        raise ExtendedReviewFigureError(f"unexpected lag in label: {label}") from error
    return f"{FEATURE_LABELS.get(feature, feature)} (Wk-{lag_int})"


def _top_labels(ranking: pd.DataFrame, strain: str, count: int = 2) -> list[str]:
    frame = ranking[ranking["strain"] == strain].sort_values("rank")
    if len(frame) < count or frame["rank"].iloc[:count].tolist() != list(range(1, count + 1)):
        raise ExtendedReviewFigureError(f"missing expected ranking rows for {strain}")
    return frame["label"].iloc[:count].astype(str).tolist()


def _surface_arrays(path: Path) -> tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        first = str(data["first_label"].item())
        second = str(data["second_label"].item())
        grid_first = np.asarray(data["grid_first"], dtype=float)
        grid_second = np.asarray(data["grid_second"], dtype=float)
        beta = np.asarray(data["beta_surface"], dtype=float)
        nonadd = np.asarray(data["fixed_context_nonadditivity"], dtype=float)
    if grid_first.shape != (21,) or grid_second.shape != (21,) or beta.shape != (21, 21) or nonadd.shape != (21, 21):
        raise ExtendedReviewFigureError(f"unexpected conditional-surface shape in {path}")
    if not np.isfinite(beta).all() or not np.isfinite(nonadd).all() or np.any(beta <= 0.0):
        raise ExtendedReviewFigureError("conditional surface contains invalid values")
    return first, second, grid_first, grid_second, beta, nonadd


def _plot_dependence(*, strain: str, focal: str, points: pd.DataFrame, root: Path) -> tuple[list[str], pd.DataFrame]:
    frame = points[(points["strain"] == strain) & (points["focal_label"] == focal)].copy()
    if len(frame) != 309 or frame["date"].nunique() != 309:
        raise ExtendedReviewFigureError(f"unexpected dependence rows for {strain}/{focal}")
    partner = str(frame["partner_label"].iloc[0])
    corr = float(frame["partner_abs_shap_corr"].iloc[0])
    if frame["partner_label"].nunique() != 1 or not np.isfinite(corr):
        raise ExtendedReviewFigureError("inconsistent persisted co-attribution partner")

    fig, ax = plt.subplots(figsize=(5.15, 3.46))
    fig.subplots_adjust(left=0.15, right=0.82, top=0.88, bottom=0.17)
    scatter = ax.scatter(frame["focal_weather_value"], frame["focal_shap"],
                         c=frame["partner_weather_value"], cmap="viridis", s=18.0,
                         alpha=0.78, linewidths=0.0, rasterized=True)
    ax.axhline(0.0, color="#262626", lw=0.8, zorder=0)
    ax.grid(axis="y", color="#DDDDDD", lw=0.55, alpha=0.9)
    ax.set_xlabel(f"{_pretty_label(focal)} value (standardized)", fontsize=7.6)
    ax.set_ylabel("SHAP attribution for fitted beta (dBeta)", fontsize=7.6)
    ax.set_title(f"{strain} | SHAP dependence: {_pretty_label(focal)}", fontsize=8.55, fontweight="bold", pad=8)
    cbar = fig.colorbar(scatter, ax=ax, pad=0.025, fraction=0.055)
    cbar.ax.tick_params(labelsize=6.3, length=2)
    cbar.set_label(f"Co-attribution partner: {_pretty_label(partner)}", fontsize=6.7, labelpad=4)
    stem = f"dependence_{strain}_{focal.replace('_mean', '').replace(':', '_').replace('-', '')}"
    return _save(fig, root, stem), frame


def _surface_support_mask(first: np.ndarray, second: np.ndarray, grid_first: np.ndarray,
                          grid_second: np.ndarray) -> np.ndarray:
    """Return observed weeks within the explicitly evaluated rectangular grid support."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1:
        raise ExtendedReviewFigureError("surface-support coordinates must be aligned one-dimensional arrays")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ExtendedReviewFigureError("surface-support coordinates contain non-finite values")
    return ((first >= float(np.min(grid_first))) & (first <= float(np.max(grid_first))) &
            (second >= float(np.min(grid_second))) & (second <= float(np.max(grid_second))))


def _surface_axis_limits(grid: np.ndarray, pad_fraction: float = 0.035) -> tuple[float, float]:
    """Tightly display the pre-evaluated support, never the unmodelled tails."""
    values = np.asarray(grid, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ExtendedReviewFigureError("surface grid is invalid")
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span <= 0.0:
        raise ExtendedReviewFigureError("surface grid has no display span")
    pad = span * float(pad_fraction)
    return lo - pad, hi + pad


def _surface_number_format(beta: np.ndarray) -> str:
    """Choose readable, non-misleading contour precision from the displayed beta span."""
    values = np.asarray(beta, dtype=float)
    if values.ndim != 2 or values.size < 4 or not np.isfinite(values).all():
        raise ExtendedReviewFigureError("conditional beta surface is invalid")
    span = float(values.max() - values.min())
    if span <= 0.0:
        raise ExtendedReviewFigureError("conditional beta surface has no numeric span")
    return "%.4f" if span < 0.02 else "%.3f"


def _draw_beta_terrain(ax: plt.Axes, *, grid_first: np.ndarray, grid_second: np.ndarray,
                       beta: np.ndarray) -> tuple[Any, Any, str]:
    """Render an auditable fitted-beta terrain with high-contrast boundaries and labels.

    The dark contours and white label halo are visual-only: they do not alter the
    evaluated support, fitted beta values, or their fixed-context interpretation.
    """
    fmt = _surface_number_format(beta)
    mesh = ax.contourf(grid_first, grid_second, beta.T, levels=18, cmap="YlGnBu", antialiased=True)
    contours = ax.contour(grid_first, grid_second, beta.T, levels=7, colors="#12354A",
                          linewidths=0.82, alpha=0.96, antialiased=True, zorder=4)
    labels = ax.clabel(contours, inline=True, inline_spacing=2, fontsize=6.65, fmt=fmt,
                       rightside_up=True, use_clabeltext=True)
    for label in labels:
        label.set_color("#102A3A")
        label.set_fontweight("semibold")
        label.set_path_effects([
            patheffects.Stroke(linewidth=2.25, foreground="white", alpha=0.92),
            patheffects.Normal(),
        ])
        label.set_zorder(6)
    return mesh, contours, fmt


def _format_surface_colorbar(cbar: Any, fmt: str) -> None:
    """Keep beta colorbar values legible even for low-amplitude fitted surfaces."""
    cbar.locator = mticker.MaxNLocator(nbins=6, min_n_ticks=4)
    cbar.formatter = mticker.FormatStrFormatter(fmt)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=6.65, length=2.4, width=0.65)


def _plot_conditional_surface(*, strain: str, path: Path, points: pd.DataFrame,
                              root: Path) -> tuple[list[str], pd.DataFrame, dict[str, Any]]:
    first, second, grid_first, grid_second, beta, nonadd = _surface_arrays(path)
    first_points = points[(points["strain"] == strain) & (points["focal_label"] == first)][["date", "focal_weather_value"]].rename(columns={"focal_weather_value": "first_value"})
    second_points = points[(points["strain"] == strain) & (points["focal_label"] == second)][["date", "focal_weather_value"]].rename(columns={"focal_weather_value": "second_value"})
    observed_grid = first_points.merge(second_points, on="date", how="inner", validate="one_to_one")
    if len(observed_grid) != 309:
        raise ExtendedReviewFigureError(f"cannot align persisted weather points for {strain} conditional surface")
    support = _surface_support_mask(observed_grid["first_value"].to_numpy(), observed_grid["second_value"].to_numpy(),
                                    grid_first, grid_second)
    in_support = observed_grid.loc[support].copy()
    if len(in_support) == 0:
        raise ExtendedReviewFigureError("conditional surface has no observed support points")

    fig, ax = plt.subplots(figsize=(5.15, 3.92))
    fig.subplots_adjust(left=0.155, right=0.82, top=0.88, bottom=0.16)
    mesh, _contours, contour_fmt = _draw_beta_terrain(ax, grid_first=grid_first, grid_second=grid_second, beta=beta)
    ax.scatter(in_support["first_value"], in_support["second_value"], s=8.2, color="#17212B", alpha=0.28,
               linewidths=0.0, rasterized=True, zorder=3)
    ax.set_xlim(*_surface_axis_limits(grid_first)); ax.set_ylim(*_surface_axis_limits(grid_second))
    ax.set_xlabel(f"{_pretty_label(first)} value (standardized)", fontsize=7.45)
    ax.set_ylabel(f"{_pretty_label(second)} value (standardized)", fontsize=7.45)
    ax.set_title(f"{strain} | Conditional fitted-beta response", fontsize=8.5, fontweight="bold", pad=8)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.025, fraction=0.055)
    _format_surface_colorbar(cbar, contour_fmt)
    cbar.set_label("Fitted beta", fontsize=6.9, labelpad=4)

    out = pd.DataFrame({"strain": strain, "first_label": first, "second_label": second,
                        "grid_first": np.repeat(grid_first, len(grid_second)),
                        "grid_second": np.tile(grid_second, len(grid_first)),
                        "conditional_beta": beta.reshape(-1),
                        "fixed_context_nonadditivity": nonadd.reshape(-1)})
    audit = {"strain": strain, "first_label": first, "second_label": second,
             "grid_first_min": float(np.min(grid_first)), "grid_first_max": float(np.max(grid_first)),
             "grid_second_min": float(np.min(grid_second)), "grid_second_max": float(np.max(grid_second)),
             "observed_week_count": int(len(observed_grid)), "observed_week_count_in_support": int(support.sum()),
             "observed_week_count_outside_support": int((~support).sum()),
             "observed_support_fraction": float(np.mean(support)),
             "display_domain": "pre-evaluated marginal 5th-95th percentile grid support"}
    return _save(fig, root, f"conditional_surface_{strain}"), out, audit


def _plot_waterfall(*, strain: str, frame: pd.DataFrame, root: Path) -> tuple[list[str], pd.DataFrame]:
    local = frame[frame["strain"] == strain].sort_values("rank", ascending=False).copy()
    if len(local) != 8 or local["event_date"].nunique() != 1:
        raise ExtendedReviewFigureError(f"unexpected local-beta-peak waterfall rows for {strain}")
    values = local["shap_value"].to_numpy(dtype=float)
    colors = np.where(values >= 0.0, "#D95F5F", "#4C78A8")
    fig, ax = plt.subplots(figsize=(5.15, 3.75))
    fig.subplots_adjust(left=0.315, right=0.965, top=0.88, bottom=0.15)
    y = np.arange(len(local))
    ax.barh(y, values, color=colors, height=0.64, edgecolor="none", alpha=0.92)
    ax.axvline(0.0, color="#202020", lw=0.82)
    x_limit = max(float(np.max(np.abs(values))) * 1.33, 1.0e-6)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_yticks(y)
    ax.set_yticklabels([_pretty_label(value) for value in local["label"]], fontsize=6.85)
    ax.set_xlabel("Local SHAP attribution for fitted beta (dBeta)", fontsize=7.4)
    ax.grid(axis="x", color="#DDDDDD", lw=0.55, alpha=0.9)
    ax.set_title(f"{strain} | Local attribution at fitted-beta maximum ({local['event_date'].iloc[0]})",
                 fontsize=8.3, fontweight="bold", pad=8)
    for yi, value in zip(y, values, strict=True):
        ax.text(value + np.sign(value or 1.0) * x_limit * 0.027, yi, f"{value:+.3f}", va="center",
                ha="left" if value >= 0 else "right", fontsize=6.25, color="#333333")
    return _save(fig, root, f"waterfall_{strain}_model_beta_peak"), local


def _plot_anatomy(*, strain: str, local: pd.DataFrame, root: Path) -> tuple[list[str], pd.DataFrame]:
    required = {"date", "observed_incidence", "fitted_incidence", "fitted_beta"}
    if not required.issubset(local.columns) or len(local) != 41:
        raise ExtendedReviewFigureError(f"unexpected local display window for {strain}")
    dates = pd.to_datetime(local["date"], errors="raise")
    labels = [column for column in local.columns if column not in required]
    if len(labels) != 8:
        raise ExtendedReviewFigureError(f"expected eight local SHAP rows for {strain}")
    matrix = local[labels].to_numpy(dtype=float).T
    if not np.isfinite(matrix).all():
        raise ExtendedReviewFigureError("local SHAP display matrix contains non-finite values")
    peak_idx = int(np.argmax(local["observed_incidence"].to_numpy(dtype=float)))
    bound = max(float(np.max(np.abs(matrix))), 1.0e-6)

    fig = plt.figure(figsize=(6.05, 5.35))
    grid = fig.add_gridspec(nrows=2, ncols=2, width_ratios=[1.0, 0.035], height_ratios=[0.79, 1.27],
                            left=0.115, right=0.90, top=0.91, bottom=0.105, hspace=0.23, wspace=0.15)
    ax_top = fig.add_subplot(grid[0, 0])
    ax_heat = fig.add_subplot(grid[1, 0], sharex=ax_top)
    cax = fig.add_subplot(grid[1, 1])
    beta_line = ax_top.plot(dates, local["fitted_beta"], color=STRAIN_COLORS[strain], lw=1.65,
                            label="Fitted beta (frozen Hard-RK4 model)")[0]
    ax_inc = ax_top.twinx()
    obs_line = ax_inc.plot(dates, local["observed_incidence"], color="#A8A8A8", lw=0.90, alpha=0.88,
                           label="Observed incidence (display only)")[0]
    ax_top.axvline(dates.iloc[peak_idx], color="#333333", lw=0.75, ls="--")
    ax_top.set_ylabel("Fitted beta", fontsize=7.15, color=STRAIN_COLORS[strain])
    ax_inc.set_ylabel("Observed incidence", fontsize=7.05, color="#666666")
    ax_top.tick_params(axis="y", labelsize=6.25, colors=STRAIN_COLORS[strain])
    ax_inc.tick_params(axis="y", labelsize=6.15, colors="#666666")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.grid(axis="y", color="#E0E0E0", lw=0.5)
    ax_top.legend([beta_line, obs_line], [beta_line.get_label(), obs_line.get_label()],
                  loc="upper left", fontsize=5.75, handlelength=1.7, labelspacing=0.28)
    ax_top.set_title(f"{strain} | Local attribution anatomy around observed-incidence peak", fontsize=8.35,
                     fontweight="bold", pad=8)

    x_dates = mdates.date2num(dates.to_numpy())
    if len(x_dates) < 2:
        raise ExtendedReviewFigureError("insufficient dates in anatomy display")
    step = float(np.median(np.diff(x_dates)))
    x_edges = np.r_[x_dates[0] - step / 2.0, (x_dates[:-1] + x_dates[1:]) / 2.0, x_dates[-1] + step / 2.0]
    y_edges = np.arange(len(labels) + 1) - 0.5
    mesh = ax_heat.pcolormesh(x_edges, y_edges, matrix, cmap="RdBu_r",
                               norm=TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound), shading="flat")
    ax_heat.axvline(dates.iloc[peak_idx], color="#333333", lw=0.75, ls="--")
    ax_heat.set_yticks(np.arange(len(labels)))
    ax_heat.set_yticklabels([_pretty_label(label) for label in labels], fontsize=6.25)
    ax_heat.invert_yaxis()
    ax_heat.set_xlabel("Calendar date", fontsize=7.3)
    ax_heat.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_heat.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_heat.tick_params(axis="x", labelsize=6.0, rotation=0)
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.ax.tick_params(labelsize=5.8, length=2)
    cbar.set_label("Local SHAP (dBeta)", fontsize=6.35, labelpad=3)
    return _save(fig, root, f"anatomy_{strain}_observed_peak_display"), local.assign(strain=strain)


def _write_readme(root: Path) -> None:
    text = """# Independent extended SHAP review figures

This immutable package redraws persisted attribution evidence from the fixed 309-week pre-2020 Hong Kong model. It does **not** retrain the Hard-RK4 neural inverse model, recompute SHAP, change weather features, or use incidence as a predictor.

- `dependence_*`: empirical SHAP dependence, coloured by its stored co-attribution partner. It is a fitted-model association display, not a causal interaction estimate.
- `conditional_surface_*`: a two-weather-variable **fixed-context** response surface of the frozen model. The axes and dots are deliberately limited to the pre-evaluated marginal 5th–95th-percentile grid support, so the figure does not visually invite model extrapolation into rare weather tails. The audit CSV records omitted tail weeks. It is not a population intervention effect or a causal mechanism.
- `waterfall_*`: local SHAP at the maximum fitted beta week, selected without incidence.
- `anatomy_*`: a predeclared ±20-week **display-only** window around the observed-incidence maximum. Incidence is shown only to locate/label the window and is never an attribution input.

All numerical source tables are copied into this package. Figures are independent files (SVG, PDF, TIFF at 600 dpi, and PNG), not preassembled panels.
"""
    (root / "README.md").write_text(text, encoding="utf-8")


def _write_manifest(*, root: Path, sources: Mapping[str, Path], names: list[str]) -> None:
    inventory = {
        str(path.relative_to(root)).replace("\\", "/"): {"sha256": _hash(path), "size_bytes": path.stat().st_size}
        for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SUCCESS.json"
    }
    manifest = {
        "schema": "hong_kong_shap_extended_review_figures/v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": "fixed 309-week Hong Kong pre-2020 extended fitted-model SHAP review",
        "n_weeks": 309, "figure_count": len(names) // 4,
        "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
        "forecast_claim_authorized": False, "causal_claim_authorized": False,
        "interpretation": "Persisted fitted-model SHAP attribution and fixed-context conditional display; not forecasting validation or causal mechanism evidence.",
        "source_artifacts": {key: {"path": str(value), "sha256": _hash(value / "SUCCESS.json")} for key, value in sources.items()},
        "figures": [f"figures/{name}" for name in names],
        "source_data": ["source_data_dependence.csv", "source_data_conditional_surfaces.csv", "conditional_surface_support_audit.csv", "source_data_waterfalls.csv", "source_data_anatomy.csv"],
        "artifact_inventory": inventory,
        "figure_contract": {
            "core_conclusion": "The frozen model's global, local and conditional SHAP patterns can be inspected as association/surrogate evidence while preserving the no-incidence-predictor and no-causal-claim boundary.",
            "archetype": "independent single-panel quantitative review", "backend": "python_matplotlib", "single_figure_priority": True,
            "reviewer_risks": ["conditional model response mistaken for intervention effect", "observed peak display window mistaken for a predictor", "local SHAP mistaken for causal contribution"],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    success = {"schema": "hong_kong_shap_extended_review_figures_success/v1", "status": "success", "success_written_last": True,
               "artifact_inventory": inventory}
    (root / "SUCCESS.json").write_text(json.dumps(success, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_extended_review_figures(*, run_dir: str | Path, shap_dir: str | Path,
                                  extended_shap_dir: str | Path, output_dir: str | Path) -> Path:
    run = Path(run_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    extended = Path(extended_shap_dir).resolve(strict=True)
    out = Path(output_dir).resolve()
    if out.exists():
        raise ExtendedReviewFigureError(f"refusing to overwrite extended review-figure directory: {out}")
    shap_manifest = _json(shap_root / "manifest.json")
    extended_manifest = _json(extended / "manifest.json")
    _assert_claim_boundary(shap_manifest, "hong_kong_beta_weather_shap/v1", run)
    _assert_claim_boundary(extended_manifest, "hong_kong_beta_weather_shap_extended/v1", run)
    if Path(str(extended_manifest.get("source_shap"))).resolve() != shap_root:
        raise ExtendedReviewFigureError("extended artifact does not point to supplied SHAP source")
    if extended_manifest.get("source_shap_success_sha256") != _hash(shap_root / "SUCCESS.json"):
        raise ExtendedReviewFigureError("extended artifact SHAP success hash mismatch")

    ranking = pd.read_csv(extended / "global_ranking.csv")
    dependence = pd.read_csv(extended / "dependence_points.csv")
    waterfall = pd.read_csv(extended / "model_beta_peak_waterfalls.csv")
    if set(ranking["strain"].unique()) != set(STRAINS) or set(dependence["strain"].unique()) != set(STRAINS):
        raise ExtendedReviewFigureError("extended source is missing required strains")
    out.mkdir(parents=True, exist_ok=False)
    figures = out / "figures"
    figures.mkdir()
    names: list[str] = []
    dependence_tables: list[pd.DataFrame] = []
    conditional_tables: list[pd.DataFrame] = []
    conditional_audits: list[dict[str, Any]] = []
    waterfall_tables: list[pd.DataFrame] = []
    anatomy_tables: list[pd.DataFrame] = []
    try:
        for strain in STRAINS:
            for focal in _top_labels(ranking, strain, count=2):
                exported, source = _plot_dependence(strain=strain, focal=focal, points=dependence, root=figures)
                names.extend(exported); dependence_tables.append(source)
            exported, source, support_audit = _plot_conditional_surface(strain=strain, path=extended / f"conditional_surface_{strain}.npz", points=dependence, root=figures)
            names.extend(exported); conditional_tables.append(source); conditional_audits.append(support_audit)
            exported, source = _plot_waterfall(strain=strain, frame=waterfall, root=figures)
            names.extend(exported); waterfall_tables.append(source)
            local = pd.read_csv(extended / f"observed_peak_local_{strain}.csv")
            exported, source = _plot_anatomy(strain=strain, local=local, root=figures)
            names.extend(exported); anatomy_tables.append(source)
        pd.concat(dependence_tables, ignore_index=True).to_csv(out / "source_data_dependence.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.concat(conditional_tables, ignore_index=True).to_csv(out / "source_data_conditional_surfaces.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.DataFrame(conditional_audits).to_csv(out / "conditional_surface_support_audit.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.concat(waterfall_tables, ignore_index=True).to_csv(out / "source_data_waterfalls.csv", index=False, encoding="utf-8", lineterminator="\n")
        pd.concat(anatomy_tables, ignore_index=True).to_csv(out / "source_data_anatomy.csv", index=False, encoding="utf-8", lineterminator="\n")
        _write_readme(out)
        _write_manifest(root=out, sources={"shap": shap_root, "extended_shap": extended}, names=names)
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--shap-dir", type=Path, required=True)
    parser.add_argument("--extended-shap-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = build_extended_review_figures(**vars(args))
    print(f"Hong Kong extended SHAP review figures completed: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
