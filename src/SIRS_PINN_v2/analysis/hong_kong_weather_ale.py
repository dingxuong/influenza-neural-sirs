"""Support-bounded fitted-model ALE robustness analysis for audited Hong Kong beta.

Only frozen weekly-mean weather predictors are varied.  Incidence is never an
input.  For calendar models, the original target week's calendar logit stays
fixed.  The 2D output is a masked local second-order ALE finite difference,
not an interpolated accumulated response across empty joint-support cells.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    load_beta_interpretation_inputs, verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.analysis.hong_kong_beta_shap import _load_model
from SIRS_PINN_v2.models.networks import (
    IndependentStrainCalendarRawLogitBetaNet, IndependentStrainRawLogitBetaNet,
)

STRAINS = ("H1", "H3", "B")
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")


class WeatherALEError(RuntimeError):
    pass


@dataclass(frozen=True)
class Candidate:
    strain: str
    first_feature: str
    first_lag: int
    second_feature: str
    second_lag: int

    @property
    def slug(self) -> str:
        return f"{self.strain}_{self.first_feature}_L{self.first_lag}_x_{self.second_feature}_L{self.second_lag}"


CANDIDATES = (
    Candidate("H1", "UV_Index_mean", 3, "AH_mean", 3),
    Candidate("H3", "UV_Index_mean", 1, "AH_mean", 1),
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise WeatherALEError(message)


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WeatherALEError(f"cannot read {path.name}: {error}") from error
    _require(isinstance(value, Mapping), f"{path.name} must be an object")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _validate_boundary_policy(policy: Mapping[str, Any], boundary: Mapping[str, Any]) -> None:
    """Fail closed unless explanation remains predictor-only and non-causal."""
    _require(policy.get("incidence_is_shap_predictor") is False, "handoff permits incidence predictor")
    _require(policy.get("future_or_holdout_incidence_allowed") is False, "handoff permits future/holdout incidence")
    _require(boundary.get("forecast_claim_authorized") is False, "handoff permits forecast claims")
    _require(boundary.get("causal_claim_authorized") is False, "handoff permits causal claims")


def _validate_handoff(root: Path, run: Path) -> Mapping[str, Any]:
    checked = verify_beta_interpretation_handoff(root)
    _require(Path(str(checked.get("source_run"))).resolve(strict=True) == run, "handoff belongs to a different source run")
    doc = _json(root / "beta_interpretation_handoff.json")
    policy, boundary = doc.get("predictor_policy", {}), doc.get("claim_boundary", {})
    _require(isinstance(policy, Mapping) and isinstance(boundary, Mapping), "handoff policy boundary malformed")
    _validate_boundary_policy(policy, boundary)
    return doc


def _feature_position(feature: str, lag: int, lags: Sequence[int], features: Sequence[str]) -> tuple[int, int]:
    _require(feature in features and int(lag) in tuple(int(v) for v in lags), "unknown feature/lag candidate")
    return tuple(int(v) for v in lags).index(int(lag)), tuple(features).index(feature)


def _quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    _require(x.ndim == 1 and x.size >= n_bins and np.isfinite(x).all(), "invalid feature values for ALE")
    _require(isinstance(n_bins, int) and n_bins >= 2, "n_bins must be an integer >= 2")
    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    _require(np.all(np.diff(edges) > 0), "duplicate quantile edges; reduce bin count instead of silently merging bins")
    return edges


def _bin_ids(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    result = np.searchsorted(np.asarray(edges)[1:-1], np.asarray(values), side="right").astype(int)
    _require(np.all((result >= 0) & (result < len(edges) - 1)), "values escaped empirical bin support")
    return result


def _prediction(values: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(values, dtype=float).reshape(-1)
    _require(x.shape == (n,) and np.isfinite(x).all(), "frozen predictor returned invalid fitted beta")
    return x


def compute_1d_ale(weather: np.ndarray, *, lag_index: int, feature_index: int,
                   predictor: Callable[[np.ndarray, np.ndarray], np.ndarray], n_bins: int = 10) -> pd.DataFrame:
    """Empirical-bin, observation-weight centered 1D ALE without labels."""
    x = np.asarray(weather, dtype=float)
    _require(x.ndim == 3 and x.shape[1:] == (4, 7), "weather must be (T,4,7)")
    _require(0 <= lag_index < 4 and 0 <= feature_index < 7, "feature position out of range")
    edges = _quantile_edges(x[:, lag_index, feature_index], n_bins)
    ids = _bin_ids(x[:, lag_index, feature_index], edges)
    local, counts = np.empty(n_bins), np.empty(n_bins, dtype=int)
    for b in range(n_bins):
        selected = np.flatnonzero(ids == b)
        _require(selected.size > 0, "empty quantile bin; refusing to impute ALE")
        lower, upper = x[selected].copy(), x[selected].copy()
        lower[:, lag_index, feature_index] = edges[b]
        upper[:, lag_index, feature_index] = edges[b + 1]
        local[b] = np.mean(_prediction(predictor(upper, selected), selected.size) - _prediction(predictor(lower, selected), selected.size))
        counts[b] = selected.size
    uncentered = np.cumsum(local) - 0.5 * local
    centered = uncentered - np.average(uncentered, weights=counts)
    rows = [{"bin_index": b, "lower_edge": float(edges[b]), "upper_edge": float(edges[b + 1]),
             "bin_center": float((edges[b] + edges[b + 1]) / 2), "observed_count": int(counts[b]),
             "local_difference": float(local[b]), "ale_uncentered": float(uncentered[b]),
             "ale_centered": float(centered[b]), "support_flag": True} for b in range(n_bins)]
    result = pd.DataFrame(rows)
    _require(abs(float(np.average(result.ale_centered, weights=result.observed_count))) < 1e-12, "ALE centering failed")
    return result


def compute_2d_local_ale(weather: np.ndarray, *, first_position: tuple[int, int], second_position: tuple[int, int],
                         predictor: Callable[[np.ndarray, np.ndarray], np.ndarray], n_bins: int = 8,
                         minimum_occupancy: int = 3) -> pd.DataFrame:
    """Support-masked local four-corner second-order ALE finite differences."""
    x = np.asarray(weather, dtype=float)
    _require(x.ndim == 3 and x.shape[1:] == (4, 7), "weather must be (T,4,7)")
    _require(first_position != second_position and minimum_occupancy >= 1, "invalid 2D ALE settings")
    (la, fa), (lb, fb) = first_position, second_position
    edge_a, edge_b = _quantile_edges(x[:, la, fa], n_bins), _quantile_edges(x[:, lb, fb], n_bins)
    id_a, id_b = _bin_ids(x[:, la, fa], edge_a), _bin_ids(x[:, lb, fb], edge_b)
    rows = []
    for a in range(n_bins):
        for b in range(n_bins):
            selected = np.flatnonzero((id_a == a) & (id_b == b)); count = selected.size
            response = float("nan")
            supported = count >= minimum_occupancy
            if supported:
                ll, lu, ul, uu = (x[selected].copy() for _ in range(4))
                ll[:, la, fa] = lu[:, la, fa] = edge_a[a]; ul[:, la, fa] = uu[:, la, fa] = edge_a[a + 1]
                ll[:, lb, fb] = ul[:, lb, fb] = edge_b[b]; lu[:, lb, fb] = uu[:, lb, fb] = edge_b[b + 1]
                response = float(np.mean(_prediction(predictor(uu, selected), count) - _prediction(predictor(ul, selected), count) - _prediction(predictor(lu, selected), count) + _prediction(predictor(ll, selected), count)))
            rows.append({"first_bin_index": a, "second_bin_index": b, "first_lower_edge": float(edge_a[a]), "first_upper_edge": float(edge_a[a + 1]), "first_bin_center": float((edge_a[a] + edge_a[a + 1]) / 2), "second_lower_edge": float(edge_b[b]), "second_upper_edge": float(edge_b[b + 1]), "second_bin_center": float((edge_b[b] + edge_b[b + 1]) / 2), "observed_count": int(count), "support_flag": bool(supported), "local_second_order_response": response})
    return pd.DataFrame(rows)


def _frozen_predictor(model: torch.nn.Module, strain_index: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Batch weather predictor that holds the target week's calendar fixed."""
    _require(0 <= strain_index < 3, "unknown strain")
    model.eval()
    def predict(modified_weather: np.ndarray, target_indices: np.ndarray) -> np.ndarray:
        x = np.array(modified_weather, dtype=np.float64, copy=True); idx = np.asarray(target_indices, dtype=int).reshape(-1)
        _require(x.shape == (idx.size, 4, 7) and idx.size > 0 and np.all(idx >= 0), "weather/index mismatch")
        with torch.no_grad():
            tensor = torch.as_tensor(x, dtype=torch.float64)
            if isinstance(model, IndependentStrainCalendarRawLogitBetaNet):
                _require(np.all(idx < model.calendar_basis.shape[0]), "calendar index outside locked source trajectory")
                weather_raw, _ = IndependentStrainRawLogitBetaNet.forward(model, tensor)
                cal = model.calendar_raw_logits()[torch.as_tensor(idx, dtype=torch.long)]
                raw = weather_raw + cal.to(dtype=weather_raw.dtype)
            elif isinstance(model, IndependentStrainRawLogitBetaNet):
                raw, _ = model(tensor)
            else:
                raise WeatherALEError("unsupported frozen model class")
            beta = F.softplus(raw) + torch.finfo(raw.dtype).eps
        return beta[:, strain_index].cpu().numpy().astype(float, copy=False)
    return predict


def _pretty(feature: str, lag: int) -> str:
    names = {"Temp_mean": "Temperature", "AH_mean": "Absolute humidity", "SO2_mean": "SO₂", "NO2_mean": "NO₂", "RSP_mean": "RSP", "O3_mean": "O₃", "UV_Index_mean": "UV index"}
    return f"{names[feature]} (Wk-{lag})"


def _save(fig: plt.Figure, root: Path, stem: str) -> list[str]:
    files = []
    for suffix, kwargs in ((".png", {"dpi": 300}), (".svg", {}), (".pdf", {}), (".tiff", {"dpi": 600})):
        path = root / f"{stem}{suffix}"; fig.savefig(path, bbox_inches="tight", **kwargs)
        files.append(str(path.relative_to(root.parent)).replace("\\", "/"))
    plt.close(fig)
    return files


def _style() -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"], "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11, "axes.linewidth": .8, "axes.spines.right": False, "axes.spines.top": False, "svg.fonttype": "none", "pdf.fonttype": 42})


def _plot_1d(table: pd.DataFrame, *, strain: str, feature: str, lag: int, root: Path) -> list[str]:
    _style(); fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    x, y = table.bin_center.to_numpy(float), table.ale_centered.to_numpy(float)
    widths = table.upper_edge.to_numpy(float) - table.lower_edge.to_numpy(float)
    ax2 = ax.twinx()
    ax2.bar(x, table.observed_count, width=.86 * widths, color="#d8dce3", alpha=.8, zorder=0)
    ax2.set_ylabel("Observed weeks / bin", color="#687182"); ax2.tick_params(axis="y", colors="#687182", labelsize=8)
    ax2.set_ylim(0, max(1, float(table.observed_count.max()) * 3.9))
    ax.axhline(0, color="#7d8794", linewidth=.9, zorder=1); ax.plot(x, y, color="#167a9b", linewidth=2.1, zorder=4)
    ax.scatter(x, y, s=34, color="#0b5f78", edgecolor="white", linewidth=.65, zorder=5)
    ax.set(xlabel=f"Standardized {_pretty(feature, lag)}", ylabel=r"Centered local ALE of fitted β (day$^{-1}$)", xlim=(float(table.lower_edge.min()), float(table.upper_edge.max())))
    ax.set_title(f"{strain} | Local fitted-beta response", loc="left", fontweight="bold", fontsize=11, pad=10)
    ax.grid(axis="y", color="#e5e7eb", linewidth=.7, zorder=0)
    return _save(fig, root, f"ale_1d_{strain}_{feature}_L{lag}")


def _fmt(values: np.ndarray) -> str:
    return ".4f" if float(np.ptp(values)) < .02 else ".3f"


def _plot_2d(table: pd.DataFrame, *, candidate: Candidate, root: Path) -> list[str]:
    _style(); n = int(table.first_bin_index.max()) + 1
    edge_a = np.r_[table.loc[table.first_bin_index == 0, "first_lower_edge"].iloc[0], [table.loc[table.first_bin_index == i, "first_upper_edge"].iloc[0] for i in range(n)]]
    edge_b = np.r_[table.loc[table.second_bin_index == 0, "second_lower_edge"].iloc[0], [table.loc[table.second_bin_index == i, "second_upper_edge"].iloc[0] for i in range(n)]]
    response, count, support = np.full((n, n), np.nan), np.zeros((n, n), int), np.zeros((n, n), bool)
    for row in table.itertuples(index=False):
        j, i = int(row.second_bin_index), int(row.first_bin_index)
        response[j, i], count[j, i], support[j, i] = float(row.local_second_order_response), int(row.observed_count), bool(row.support_flag)
    values = response[np.isfinite(response)]; _require(values.size > 0, "no 2D cells meet the predeclared support threshold")
    scale = max(abs(float(values.min())), abs(float(values.max())), 1e-8)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#edf0f3")
    fig, ax = plt.subplots(figsize=(6, 4.9), constrained_layout=True)
    mesh = ax.pcolormesh(edge_a, edge_b, np.ma.masked_invalid(response), cmap=cmap, vmin=-scale, vmax=scale, shading="flat")
    for edge in edge_a: ax.axvline(edge, color="white", linewidth=.55, alpha=.9, zorder=3)
    for edge in edge_b: ax.axhline(edge, color="white", linewidth=.55, alpha=.9, zorder=3)
    fmt = _fmt(values)
    for j in range(n):
        for i in range(n):
            cx, cy = (edge_a[i] + edge_a[i + 1]) / 2, (edge_b[j] + edge_b[j + 1]) / 2
            if support[j, i]:
                color = "white" if abs(response[j, i]) > .53 * scale else "#17202a"
                ax.text(cx, cy, f"{response[j,i]:{fmt}}\nn={count[j,i]}", ha="center", va="center", fontsize=7.6, fontweight="semibold", color=color, zorder=4)
            else:
                ax.text(cx, cy, f"n={count[j,i]}\nunsupported", ha="center", va="center", fontsize=6.5, color="#667085", zorder=4)
                ax.add_patch(plt.Rectangle((edge_a[i], edge_b[j]), edge_a[i+1]-edge_a[i], edge_b[j+1]-edge_b[j], fill=False, hatch="///", edgecolor="#c4c9d1", linewidth=0, zorder=3.5))
    ax.set(xlabel=f"Standardized {_pretty(candidate.first_feature, candidate.first_lag)}", ylabel=f"Standardized {_pretty(candidate.second_feature, candidate.second_lag)}")
    ax.set_title(f"{candidate.strain} | Local paired fitted-beta response", loc="left", fontweight="bold", fontsize=11, pad=10)
    cbar = fig.colorbar(mesh, ax=ax, pad=.02); cbar.set_label(r"Local second-order fitted β response (day$^{-1}$)", fontsize=9); cbar.ax.tick_params(labelsize=8)
    return _save(fig, root, f"ale_2d_local_{candidate.slug}")


def _screen(root: Path) -> pd.DataFrame:
    x = pd.read_csv(root / "candidate_mechanism_evidence_table.csv")
    required = {"strain", "first_shap_rank", "second_shap_rank", "combined_global_share", "conditional_beta_range", "observed_support_fraction", "stable_weather_pysr_r2_full", "stable_weather_pysr_formula_complexity", "stable_weather_pysr_mentions_of_selected_pair"}
    _require(required.issubset(x.columns), "candidate evidence table lacks required fields")
    return x


def _summary(one: pd.DataFrame, two: pd.DataFrame) -> dict[str, Any]:
    values = one.ale_centered.to_numpy(float); local = two.loc[two.support_flag, "local_second_order_response"].to_numpy(float)
    return {"range": float(np.ptp(values)), "direction": "increasing" if values[-1]-values[0] > 1e-8 else "decreasing" if values[-1]-values[0] < -1e-8 else "flat", "supported_fraction": float(two.support_flag.mean()), "local_mean": float(np.mean(np.abs(local))), "local_max": float(np.max(np.abs(local)))}


def _evidence(screen: pd.DataFrame, records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in records:
        c, first, second, pair = item["candidate"], item["first"], item["second"], item["pair"]
        source = screen.loc[screen.strain == c.strain]; _require(len(source) == 1, "candidate screen must provide one row per strain")
        s = source.iloc[0]; overlap, r2 = int(s.stable_weather_pysr_mentions_of_selected_pair), float(s.stable_weather_pysr_r2_full)
        label = "concordant" if overlap == 2 and r2 >= .6 else "partial" if overlap >= 1 or r2 >= .35 else "insufficient_support"
        rows.append({"strain": c.strain, "pair": f"{_pretty(c.first_feature,c.first_lag)} × {_pretty(c.second_feature,c.second_lag)}", "first_shap_rank": int(s.first_shap_rank), "second_shap_rank": int(s.second_shap_rank), "global_shap_share": float(s.combined_global_share), "conditional_beta_range": float(s.conditional_beta_range), "conditional_surface_support_fraction": float(s.observed_support_fraction), "first_ale_range": first["range"], "first_ale_direction": first["direction"], "second_ale_range": second["range"], "second_ale_direction": second["direction"], "local_2d_supported_fraction": pair["supported_fraction"], "local_2d_abs_mean": pair["local_mean"], "local_2d_abs_max": pair["local_max"], "stable_weather_pysr_r2": r2, "stable_weather_pysr_complexity": int(s.stable_weather_pysr_formula_complexity), "stable_weather_pysr_pair_member_overlap": overlap, "concordance_label": label, "claim_boundary": "fitted-model cross-summary only; not causal, intervention, or forecast evidence"})
    return pd.DataFrame(rows)


def _readme(root: Path) -> None:
    root.joinpath("README.md").write_text("""# Support-bounded Hong Kong weather ALE package

This immutable package evaluates only the frozen audited fitted-beta model for the 309-week Hong Kong pre-2020 trajectory. It neither retrains the PINN nor modifies Hard-RK4 evaluation. Observed incidence and future/holdout incidence are not predictors.

- **1D ALE** uses empirical quantile-bin local differences, accumulated and observation-weight centered.
- **2D local paired response** is a four-corner second-order ALE-derived difference. Only bins with at least three observed weeks are coloured. Unsupported cells are hatched and are neither interpolated nor accumulated across.
- **Calendar context** remains fixed at each target week while only weather changes.

These are fitted-model robustness summaries under correlated meteorological predictors, not causal population effects, mechanisms, interventions, or forecast validation.
""", encoding="utf-8")


def build_weather_ale(*, run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path,
                      handoff_dir: str | Path, candidate_dir: str | Path, output_dir: str | Path,
                      one_d_bins: int = 10, two_d_bins: int = 8, minimum_occupancy: int = 3) -> Path:
    """Build an immutable, support-bounded ALE package from audited artifacts."""
    run, diagnostics, dataset, handoff, screen_root = (Path(v).resolve(strict=True) for v in (run_dir, diagnostics_dir, dataset_dir, handoff_dir, candidate_dir))
    out = Path(output_dir).resolve()
    if out.exists():
        raise WeatherALEError(f"refusing to overwrite ALE output directory: {out}")
    _require((one_d_bins, two_d_bins, minimum_occupancy) == (10, 8, 3), "locked ALE protocol is 10 1D bins, 8x8 2D bins, occupancy >=3")
    handoff_doc = _validate_handoff(handoff, run)
    screen_manifest = _json(screen_root / "manifest.json")
    _require(screen_manifest.get("schema") == "hong_kong_weather_candidate_evidence/v1", "candidate screen schema mismatch")
    _require(screen_manifest.get("incidence_used_as_predictor") is False and screen_manifest.get("future_or_holdout_incidence_allowed") is False, "candidate screen violates predictor policy")
    _require(screen_manifest.get("forecast_claim_authorized") is False and screen_manifest.get("causal_claim_authorized") is False, "candidate screen violates claim boundary")
    screen = _screen(screen_root)
    inputs = load_beta_interpretation_inputs(run, diagnostics, dataset)
    _require(tuple(inputs.strains) == STRAINS and tuple(inputs.feature_order) == FEATURES and tuple(inputs.lag_order) == (4, 3, 2, 1), "frozen weekly mean feature contract changed")
    model, checkpoint = _load_model(run)
    _require(checkpoint.get("model_class") == inputs.metadata.get("model_class"), "checkpoint and audit handoff model differ")
    out.mkdir(parents=True, exist_ok=False); figures, source = out / "figures", out / "source_data"; figures.mkdir(); source.mkdir()
    records, figure_files = [], []
    try:
        for candidate in CANDIDATES:
            predictor = _frozen_predictor(model, STRAINS.index(candidate.strain))
            first_position = _feature_position(candidate.first_feature, candidate.first_lag, inputs.lag_order, inputs.feature_order)
            second_position = _feature_position(candidate.second_feature, candidate.second_lag, inputs.lag_order, inputs.feature_order)
            first = compute_1d_ale(inputs.weather, lag_index=first_position[0], feature_index=first_position[1], predictor=predictor, n_bins=one_d_bins)
            second = compute_1d_ale(inputs.weather, lag_index=second_position[0], feature_index=second_position[1], predictor=predictor, n_bins=one_d_bins)
            pair = compute_2d_local_ale(inputs.weather, first_position=first_position, second_position=second_position, predictor=predictor, n_bins=two_d_bins, minimum_occupancy=minimum_occupancy)
            pair_label = f"{_pretty(candidate.first_feature,candidate.first_lag)} × {_pretty(candidate.second_feature,candidate.second_lag)}"
            for name, table in (("1d_first", first), ("1d_second", second), ("2d_local", pair)):
                table.insert(0, "strain", candidate.strain); table.insert(1, "candidate_pair", pair_label); table.insert(2, "response", "positive_physical_fitted_beta_per_day"); table.insert(3, "incidence_used_as_predictor", False); table.insert(4, "future_or_holdout_incidence_allowed", False)
                table.to_csv(source / f"{name}_{candidate.slug}.csv", index=False)
            figure_files += _plot_1d(first, strain=candidate.strain, feature=candidate.first_feature, lag=candidate.first_lag, root=figures)
            figure_files += _plot_1d(second, strain=candidate.strain, feature=candidate.second_feature, lag=candidate.second_lag, root=figures)
            figure_files += _plot_2d(pair, candidate=candidate, root=figures)
            records.append({"candidate": candidate, "first": _summary(first, pair), "second": _summary(second, pair), "pair": _summary(first, pair)})
        evidence = _evidence(screen.loc[screen.strain.isin(("H1", "H3"))], records)
        evidence.to_csv(out / "cross_method_candidate_evidence.csv", index=False)
        lines = ["# Cross-method candidate evidence", "", "This table compares fitted-model summaries only. Its labels do not establish causal meteorological mechanisms or forecasting performance.", ""]
        for row in evidence.itertuples(index=False):
            lines += [f"## {row.strain}: {row.pair}", "", f"- Global SHAP share: {row.global_shap_share:.2%}; ranks {row.first_shap_rank} and {row.second_shap_rank}.", f"- Conditional fitted-beta range: {row.conditional_beta_range:.4f} day⁻¹ within {row.conditional_surface_support_fraction:.1%} evaluated support.", f"- 1D ALE directions/ranges: {row.first_ale_direction} ({row.first_ale_range:.4f} day⁻¹) and {row.second_ale_direction} ({row.second_ale_range:.4f} day⁻¹).", f"- Supported 2D local cells: {row.local_2d_supported_fraction:.1%}; mean/max absolute paired response {row.local_2d_abs_mean:.4f}/{row.local_2d_abs_max:.4f} day⁻¹.", f"- Stable weather-only PySR: R²={row.stable_weather_pysr_r2:.3f}; complexity={row.stable_weather_pysr_complexity}; selected-pair term overlap={row.stable_weather_pysr_pair_member_overlap}/2.", f"- Cross-summary label: **{row.concordance_label}**. {row.claim_boundary}.", ""]
        (out / "cross_method_candidate_evidence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        _readme(out)
        inventory = {str(p.relative_to(out)).replace("\\", "/"): {"sha256": _hash(p), "size_bytes": p.stat().st_size} for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SUCCESS.json"}
        manifest = {"schema": "hong_kong_weather_ale/v1", "created_at_utc": _utc(), "scope": "support-bounded fitted-model ALE robustness analysis for predeclared H1/H3 Hong Kong candidates", "trajectory": {"n_weeks": len(inputs.dates), "start": str(inputs.dates[0]), "end": str(inputs.dates[-1])}, "method": {"one_d": "10 empirical quantile bins; accumulated local differences centered by empirical occupancy", "two_d": "8x8 local four-corner second-order ALE-derived difference; display only occupancy >=3", "calendar": "original target-week calendar raw logit held fixed", "predictors": "weekly_mean weather lag representation only"}, "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False, "forecast_claim_authorized": False, "causal_claim_authorized": False, "interpretation": "fitted-model local response / exploratory robustness analysis; not causal, intervention, or forecast evidence", "source_artifacts": {"run": {"path": str(run), "sha256": _hash(run / "_SUCCESS.json")}, "diagnostics": {"path": str(diagnostics), "sha256": _hash(diagnostics / "SUCCESS.json")}, "handoff": {"path": str(handoff), "sha256": _hash(handoff / "SUCCESS.json")}, "candidate_screen": {"path": str(screen_root), "sha256": _hash(screen_root / "SUCCESS.json")}}, "handoff_schema": handoff_doc.get("schema"), "model_class": checkpoint.get("model_class"), "figures": figure_files, "source_data": sorted(str(p.relative_to(out)).replace("\\", "/") for p in source.glob("*.csv")), "artifact_inventory": inventory}
        _write_json(out / "manifest.json", manifest)
        inventory = {str(p.relative_to(out)).replace("\\", "/"): {"sha256": _hash(p), "size_bytes": p.stat().st_size} for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SUCCESS.json"}
        _write_json(out / "SUCCESS.json", {"schema": "hong_kong_weather_ale_success/v1", "status": "success", "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": inventory})
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("run-dir", "diagnostics-dir", "dataset-dir", "handoff-dir", "candidate-dir", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--one-d-bins", type=int, default=10); parser.add_argument("--two-d-bins", type=int, default=8); parser.add_argument("--minimum-occupancy", type=int, default=3)
    args = parser.parse_args(); result = build_weather_ale(**vars(args))
    print(f"Hong Kong support-bounded weather ALE completed and audited: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

