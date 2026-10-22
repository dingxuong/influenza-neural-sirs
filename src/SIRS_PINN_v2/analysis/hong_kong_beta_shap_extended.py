"""Extended, evidence-bounded SHAP diagnostics for a frozen Hong Kong beta handoff.

The module reads saved weather-only SHAP values and a frozen checkpoint. It can
use observed incidence only to label a descriptive local display window; it is
never a beta/SHAP predictor.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError, load_beta_interpretation_inputs,
    verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.analysis.hong_kong_beta_shap import _TargetWeekWeatherWrapper, _load_model

STRAINS = ("H1", "H3", "B")
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")
LAGS = (4, 3, 2, 1)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, data: Mapping[str, Any]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.replace(path)


def _csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader(); writer.writerows(rows)
        temporary = Path(stream.name)
    temporary.replace(path)


def _label(flat_index: int) -> tuple[str, int, str]:
    lag_index, feature_index = divmod(int(flat_index), len(FEATURES))
    feature, lag = FEATURES[feature_index], LAGS[lag_index]
    return feature, lag, f"{feature}:L{lag}"


def _top(vector: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.asarray(vector, dtype=float).ravel())[:int(k)]


def _load_base(shap_dir: Path, handoff: Path) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
    try:
        manifest = json.loads((shap_dir / "manifest.json").read_text(encoding="utf-8"))
        success = json.loads((shap_dir / "SUCCESS.json").read_text(encoding="utf-8"))
        with np.load(shap_dir / "shap_values.npz", allow_pickle=False) as source:
            values = np.asarray(source["shap_values"], dtype=float)
            dates = np.asarray(source["dates"], dtype=str)
            features = tuple(np.asarray(source["feature_order"], dtype=str).tolist())
            lags = tuple(np.asarray(source["lag_week_order"], dtype=int).tolist())
            strains = tuple(np.asarray(source["strain_order"], dtype=str).tolist())
    except (OSError, ValueError, KeyError, UnicodeError, json.JSONDecodeError) as error:
        raise BetaInterpretationContractError(f"cannot load saved SHAP artifact: {error}") from error
    if success.get("status") != "success" or success.get("success_written_last") is not True:
        raise BetaInterpretationContractError("SHAP success contract failed")
    inventory = success.get("artifact_inventory")
    if not isinstance(inventory, Mapping):
        raise BetaInterpretationContractError("SHAP inventory missing")
    for name, record in inventory.items():
        artifact = shap_dir / str(name)
        if not artifact.is_file() or record.get("sha256") != _hash(artifact):
            raise BetaInterpretationContractError(f"SHAP inventory mismatch: {artifact}")
    if manifest.get("schema") != "hong_kong_beta_weather_shap/v1":
        raise BetaInterpretationContractError("unexpected SHAP schema")
    if manifest.get("incidence_used_as_predictor") is not False or manifest.get("future_or_holdout_incidence_allowed") is not False:
        raise BetaInterpretationContractError("SHAP incidence policy failed")
    if manifest.get("forecast_claim_authorized") is not False or manifest.get("causal_claim_authorized") is not False:
        raise BetaInterpretationContractError("SHAP claim boundary failed")
    if Path(str(manifest.get("source_handoff"))).resolve() != handoff.resolve():
        raise BetaInterpretationContractError("SHAP handoff directory mismatch")
    if manifest.get("source_handoff_sha256") != _hash(handoff / "beta_interpretation_handoff.json"):
        raise BetaInterpretationContractError("SHAP handoff hash mismatch")
    if values.ndim != 4 or values.shape[1:] != (3, 4, 7) or dates.shape != (values.shape[0],):
        raise BetaInterpretationContractError("SHAP shape/date contract failed")
    if features != FEATURES or lags != LAGS or strains != STRAINS or not np.isfinite(values).all():
        raise BetaInterpretationContractError("SHAP representation contract failed")
    return values, dates, manifest


def _trajectory(inputs: Any) -> pd.DataFrame:
    try:
        table = pd.read_csv(Path(inputs.source_run) / "trajectory.csv")
    except (OSError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load frozen trajectory: {error}") from error
    columns = {"date"}
    for strain in STRAINS:
        columns |= {f"observed_{strain}", f"fitted_{strain}"}
    if not columns.issubset(table.columns) or tuple(table["date"].astype(str)) != tuple(np.asarray(inputs.dates, dtype=str)):
        raise BetaInterpretationContractError("trajectory alignment contract failed")
    return table


def _partner(shap_flat: np.ndarray, focal: int) -> tuple[int, float]:
    scores = np.full(shap_flat.shape[1], -np.inf)
    for candidate in range(shap_flat.shape[1]):
        if candidate != focal and np.std(shap_flat[:, focal]) > 0.0 and np.std(shap_flat[:, candidate]) > 0.0:
            scores[candidate] = abs(float(np.corrcoef(shap_flat[:, focal], shap_flat[:, candidate])[0, 1]))
    result = int(np.argmax(scores))
    if not np.isfinite(scores[result]):
        raise BetaInterpretationContractError("co-attribution partner unavailable")
    return result, float(scores[result])


def _surface(model: torch.nn.Module, weather: np.ndarray, target: int, strain: int,
             first: int, second: int, grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat = np.asarray(weather, dtype=float).reshape(len(weather), -1)
    grid1 = np.quantile(flat[:, first], np.linspace(0.05, 0.95, grid_size))
    grid2 = np.quantile(flat[:, second], np.linspace(0.05, 0.95, grid_size))
    # `weather` may originate from a read-only persisted array; copy before PyTorch wraps it.
    baseline = np.asarray(weather[target], dtype=float).reshape(-1).copy()
    first_mesh, second_mesh = np.meshgrid(grid1, grid2, indexing="ij")
    pairs = np.tile(baseline, (grid_size * grid_size, 1))
    pairs[:, first], pairs[:, second] = first_mesh.ravel(), second_mesh.ravel()
    wrapper = _TargetWeekWeatherWrapper(model, target).eval()
    with torch.no_grad():
        pair_beta = np.asarray(wrapper(torch.as_tensor(pairs.reshape(-1, 4, 7), dtype=torch.float64))[:, strain], dtype=float)
        base_beta = float(wrapper(torch.as_tensor(baseline.reshape(1, 4, 7), dtype=torch.float64))[0, strain])
        only1, only2 = np.tile(baseline, (grid_size, 1)), np.tile(baseline, (grid_size, 1))
        only1[:, first], only2[:, second] = grid1, grid2
        beta1 = np.asarray(wrapper(torch.as_tensor(only1.reshape(-1, 4, 7), dtype=torch.float64))[:, strain], dtype=float)
        beta2 = np.asarray(wrapper(torch.as_tensor(only2.reshape(-1, 4, 7), dtype=torch.float64))[:, strain], dtype=float)
    surface = pair_beta.reshape(grid_size, grid_size)
    return grid1, grid2, surface, surface - beta1[:, None] - beta2[None, :] + base_beta


def _figure_global(rows: list[dict[str, Any]], folder: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, strain in zip(axes, STRAINS):
        subset = [item for item in rows if item["strain"] == strain][:10][::-1]
        axis.barh([item["label"] for item in subset], [item["mean_abs_shap"] for item in subset], color="#3b78a8")
        axis.set_title(strain); axis.set_xlabel("mean |SHAP| on fitted beta")
        axis.grid(axis="x", alpha=.25, linestyle=":")
    fig.suptitle("Frozen M1: weather-only SHAP global ranking")
    fig.savefig(folder / "global_lag_feature_ranking.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def _figure_dependence(strain: str, points: pd.DataFrame, pairs: pd.DataFrame, folder: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for axis, (_, pair) in zip(axes.ravel(), pairs.iterrows()):
        part = points[points["focal_label"] == pair.focal_label]
        plot = axis.scatter(part.focal_weather_value, part.focal_shap, c=part.partner_weather_value,
                            cmap="viridis", alpha=.72, s=17, linewidths=0)
        axis.axhline(0, color="black", lw=.8, ls="--")
        axis.set_title(f"{pair.focal_label}; colour: {pair.partner_label}", fontsize=9)
        axis.set_xlabel("standardised weather value"); axis.set_ylabel("SHAP contribution")
        axis.grid(alpha=.2, linestyle=":"); fig.colorbar(plot, ax=axis, label="partner value")
    fig.suptitle(f"{strain}: empirical dependence / co-attribution view (not causal interaction)")
    fig.savefig(folder / f"dependence_{strain}.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def _figure_matrix(strain: str, corr: np.ndarray, labels: list[str], folder: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.2, 7), constrained_layout=True)
    image = axis.imshow(abs(corr), vmin=0, vmax=1, cmap="YlOrRd")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(len(labels)), labels, fontsize=8)
    for row in range(len(labels)):
        for col in range(len(labels)):
            axis.text(col, row, f"{abs(corr[row, col]):.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, label="|Pearson r| of SHAP contributions")
    axis.set_title(f"{strain}: co-attribution matrix (not a causal interaction)")
    fig.savefig(folder / f"co_attribution_{strain}.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def _figure_waterfall(strain: str, frame: pd.DataFrame, folder: Path) -> None:
    frame = frame.sort_values("rank", ascending=False)
    fig, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    axis.barh(frame.label, frame.shap_value, color=np.where(frame.shap_value >= 0, "#b64242", "#2d6ca2"))
    axis.axvline(0, color="black", lw=.8); axis.grid(axis="x", alpha=.25, linestyle=":")
    axis.set_xlabel("SHAP contribution to fitted beta")
    axis.set_title(f"{strain}: model-beta-peak local attribution ({frame.event_date.iloc[0]})")
    fig.savefig(folder / f"model_beta_peak_waterfall_{strain}.png", dpi=220, bbox_inches="tight"); plt.close(fig)



def _figure_local(strain: str, local: pd.DataFrame, dates: pd.Series, folder: Path) -> None:
    """Plot descriptive observed-peak window; incidence is display-only."""
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                    gridspec_kw={"height_ratios": (1, 1.35)}, constrained_layout=True)
    ax0.plot(dates, local["observed_incidence"], color="#444444", lw=1.8, label="observed incidence")
    ax0.plot(dates, local["fitted_incidence"], color="#c0392b", lw=1.5, label="fitted incidence")
    ax0.set_ylabel("incidence"); ax0.legend(frameon=False, ncol=2); ax0.grid(alpha=.2, ls=":")
    matrix = np.stack(local["local_shap_matrix"].to_list(), axis=0)
    labels = list(local["local_shap_labels"].iloc[0])
    ax1.imshow(matrix.T, aspect="auto", cmap="RdBu_r",
               interpolation="nearest", extent=[0, len(local), 0, matrix.shape[1]])
    ax1.set_yticks(np.arange(matrix.shape[1]) + .5, labels)
    ax1.set_ylabel("top local SHAP features"); ax1.set_xlabel("week in observed-peak display window")
    ax1.set_title("Weather SHAP contribution to fitted beta (display window only)")
    fig.suptitle(f"{strain}: observed-incidence peak ±20 weeks; descriptive, not a training window")
    fig.savefig(folder / f"observed_peak_local_{strain}.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SUCCESS.json":
            records[str(path.relative_to(root)).replace("\\", "/")] = {
                "sha256": _hash(path), "size_bytes": path.stat().st_size
            }
    return records


def _validate_extended_policy(manifest: Mapping[str, Any]) -> None:
    """Fail closed if an extended artifact weakens the interpretation boundary."""
    required_false = ("incidence_used_as_predictor", "future_or_holdout_incidence_allowed",
                      "forecast_claim_authorized", "causal_claim_authorized")
    if any(manifest.get(key) is not False for key in required_false):
        raise BetaInterpretationContractError("extended SHAP policy boundary failed")
    if "display window" not in str(manifest.get("incidence_use", "")):
        raise BetaInterpretationContractError("incidence use is not restricted to a display window")
    if "not causal" not in str(manifest.get("dependence_semantics", "")):
        raise BetaInterpretationContractError("dependence semantics are not bounded")
    if "not a causal" not in str(manifest.get("conditional_surface_semantics", "")):
        raise BetaInterpretationContractError("conditional surface semantics are not bounded")


def build_extended_shap_artifact(*, run_dir: str | Path, diagnostics_dir: str | Path,
                                  dataset_dir: str | Path, handoff_dir: str | Path,
                                  shap_dir: str | Path, output_dir: str | Path,
                                  top_k: int = 4, matrix_k: int = 8,
                                  surface_grid_size: int = 25,
                                  local_radius: int = 20) -> Path:
    """Create versioned extended SHAP diagnostics from the frozen handoff.

    The only model inputs are the locked weather tensor and fixed target-week
    calendar nuisance terms. Observed incidence is loaded after replay solely
    to label a descriptive peak window and is never used in attribution.
    """
    if not (1 <= top_k <= 8 and 2 <= matrix_k <= 28 and 5 <= surface_grid_size <= 51):
        raise BetaInterpretationContractError("extended SHAP parameter contract failed")
    handoff = Path(handoff_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    source_shap = Path(shap_dir).resolve(strict=True)
    values, shap_dates, source_manifest = _load_base(source_shap, handoff)
    if tuple(shap_dates.tolist()) != tuple(np.asarray(inputs.dates, dtype=str).tolist()):
        raise BetaInterpretationContractError("SHAP dates do not match interpretation handoff")
    if values.shape[0] != len(inputs.dates):
        raise BetaInterpretationContractError("SHAP trajectory length mismatch")
    trajectory = _trajectory(inputs)
    model, checkpoint = _load_model(inputs.source_run)

    root = Path(output_dir).resolve()
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite extended SHAP directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    figures = root / "figures"; figures.mkdir()
    try:
        global_rows: list[dict[str, Any]] = []
        dependence_rows: list[dict[str, Any]] = []
        pair_rows: list[dict[str, Any]] = []
        surface_rows: list[dict[str, Any]] = []
        waterfall_rows: list[dict[str, Any]] = []
        local_rows: list[dict[str, Any]] = []
        top_by_strain: dict[str, list[int]] = {}
        flat_weather = np.asarray(inputs.weather, dtype=float).reshape(len(inputs.weather), -1)
        flat_shap = values.reshape(len(values), len(STRAINS), -1)
        for si, strain in enumerate(STRAINS):
            mean_abs = np.mean(np.abs(flat_shap[:, si]), axis=0)
            order = np.argsort(-mean_abs)
            top_by_strain[strain] = [int(x) for x in order[:top_k]]
            total = float(mean_abs.sum())
            for rank, index in enumerate(order[:max(matrix_k, top_k)], start=1):
                feature, lag, label = _label(int(index))
                global_rows.append({"strain": strain, "rank": rank, "feature": feature,
                                    "lag_week": lag, "label": label,
                                    "mean_abs_shap": float(mean_abs[index]),
                                    "mean_signed_shap": float(np.mean(flat_shap[:, si, index])),
                                    "global_share": float(mean_abs[index] / total) if total else 0.0})
            selected = top_by_strain[strain]
            for index in selected:
                partner, corr = _partner(flat_shap[:, si], index)
                f, lag, label = _label(index); pf, plag, plabel = _label(partner)
                for t in range(len(inputs.dates)):
                    dependence_rows.append({"strain": strain, "date": str(inputs.dates[t]),
                        "focal_label": label, "focal_feature": f, "focal_lag_week": lag,
                        "focal_weather_value": float(flat_weather[t, index]),
                        "focal_shap": float(flat_shap[t, si, index]),
                        "partner_label": plabel, "partner_feature": pf,
                        "partner_lag_week": plag, "partner_weather_value": float(flat_weather[t, partner]),
                        "partner_abs_shap_corr": corr})
                pair_rows.append({"strain": strain, "focal_label": label, "partner_label": plabel,
                                  "partner_abs_shap_corr": corr})
            top_matrix = order[:matrix_k]
            corr_mat = np.corrcoef(flat_shap[:, si, top_matrix].T)
            if np.ndim(corr_mat) == 0: corr_mat = np.ones((1, 1))
            labels = [_label(int(index))[2] for index in top_matrix]
            np.savez_compressed(root / f"co_attribution_{strain}.npz", labels=np.asarray(labels),
                                correlation=np.asarray(corr_mat, dtype=float))
            _figure_matrix(strain, np.asarray(corr_mat, dtype=float), labels, figures)
            for i, a in enumerate(top_matrix):
                for j, b in enumerate(top_matrix):
                    pair_rows.append({"strain": strain, "focal_label": labels[i], "partner_label": labels[j],
                                      "partner_abs_shap_corr": float(abs(corr_mat[i, j]))})
            # Fixed-context two-variable response and non-additivity for the two strongest terms.
            if len(selected) >= 2:
                first, second = selected[:2]
                g1, g2, surface, nonadd = _surface(model, inputs.weather, int(np.argmax(inputs.beta[:, si])), si,
                                                     first, second, surface_grid_size)
                np.savez_compressed(root / f"conditional_surface_{strain}.npz",
                                    first_label=_label(first)[2], second_label=_label(second)[2],
                                    grid_first=g1, grid_second=g2, beta_surface=surface,
                                    fixed_context_nonadditivity=nonadd)
                for i in range(surface_grid_size):
                    for j in range(surface_grid_size):
                        surface_rows.append({"strain": strain, "first_label": _label(first)[2],
                            "second_label": _label(second)[2], "grid_first": float(g1[i]), "grid_second": float(g2[j]),
                            "conditional_beta": float(surface[i, j]), "fixed_context_nonadditivity": float(nonadd[i, j])})
            peak_idx = int(np.argmax(inputs.beta[:, si]))
            contribution = flat_shap[peak_idx, si]
            selected_waterfall = np.argsort(-np.abs(contribution))[:matrix_k]
            waterfall_frame = []
            for rank, index in enumerate(selected_waterfall, start=1):
                feature, lag, label = _label(int(index))
                row = {"strain": strain, "event_date": str(inputs.dates[peak_idx]), "rank": rank,
                       "label": label, "feature": feature, "lag_week": lag,
                       "shap_value": float(contribution[index]), "weather_value": float(flat_weather[peak_idx, index])}
                waterfall_rows.append(row); waterfall_frame.append(row)
            _figure_waterfall(strain, pd.DataFrame(waterfall_frame), figures)
            # Observed-incidence peak is only a display-window selector.
            observed = trajectory[f"observed_{strain}"].to_numpy(dtype=float)
            observed_peak = int(np.argmax(observed))
            lo, hi = max(0, observed_peak - local_radius), min(len(observed), observed_peak + local_radius + 1)
            local_index = np.arange(lo, hi)
            local_top = np.argsort(-np.mean(np.abs(flat_shap[local_index, si]), axis=0))[:matrix_k]
            local_labels = [_label(int(index))[2] for index in local_top]
            local_matrix = pd.DataFrame(flat_shap[local_index, si][:, local_top], columns=local_labels)
            local_table = pd.DataFrame({"date": np.asarray(inputs.dates)[local_index],
                "observed_incidence": observed[local_index], "fitted_incidence": trajectory[f"fitted_{strain}"].to_numpy(dtype=float)[local_index],
                "fitted_beta": inputs.beta[local_index, si]})
            for col in local_labels: local_table[col] = local_matrix[col].to_numpy()
            local_table.to_csv(root / f"observed_peak_local_{strain}.csv", index=False)
            local_rows.extend({"strain": strain, "date": str(inputs.dates[t]), "observed_peak_date": str(inputs.dates[observed_peak]),
                "observed_peak_index": observed_peak, "label": label, "shap_value": float(flat_shap[t, si, index])}
                for t, index in ((t, int(index)) for t in local_index for index in local_top))
            local_for_plot = local_table.copy()
            local_for_plot["local_shap_matrix"] = list(local_matrix.to_numpy())
            local_for_plot["local_shap_labels"] = [local_labels] * len(local_for_plot)
            _figure_local(strain, local_for_plot, pd.to_datetime(local_table["date"]), figures)

        _figure_global(global_rows, figures)
        _figure_dependence("all", pd.DataFrame(dependence_rows), pd.DataFrame(pair_rows).drop_duplicates(subset=["strain", "focal_label"]).head(12), figures) if False else None
        for strain in STRAINS:
            _figure_dependence(strain, pd.DataFrame([r for r in dependence_rows if r["strain"] == strain]),
                               pd.DataFrame([r for r in pair_rows if r["strain"] == strain]).drop_duplicates(subset=["focal_label"]).head(4), figures)
        _csv(root / "global_ranking.csv", global_rows,
             ["strain", "rank", "feature", "lag_week", "label", "mean_abs_shap", "mean_signed_shap", "global_share"])
        _csv(root / "dependence_points.csv", dependence_rows, list(dependence_rows[0].keys()))
        _csv(root / "co_attribution_pairs.csv", pair_rows, ["strain", "focal_label", "partner_label", "partner_abs_shap_corr"])
        _csv(root / "conditional_surfaces.csv", surface_rows, list(surface_rows[0].keys()))
        _csv(root / "model_beta_peak_waterfalls.csv", waterfall_rows, list(waterfall_rows[0].keys()))
        _csv(root / "observed_peak_local_long.csv", local_rows, list(local_rows[0].keys()))
        manifest = {"schema": "hong_kong_beta_weather_shap_extended/v1", "created_at_utc": _utc(),
            "source_handoff": str(handoff), "source_handoff_sha256": _hash(handoff / "beta_interpretation_handoff.json"),
            "source_shap": str(source_shap), "source_shap_success_sha256": _hash(source_shap / "SUCCESS.json"),
            "source_run": str(inputs.source_run), "source_model_class": checkpoint.get("model_class"),
            "representation": {"feature_order": list(FEATURES), "lag_order": list(LAGS), "weather_shape": list(inputs.weather.shape)},
            "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
            "incidence_use": "observed incidence selects and labels descriptive peak±20-week display window only",
            "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "dependence_semantics": "empirical SHAP dependence with co-attribution colour; not causal interaction",
            "conditional_surface_semantics": "fixed-context conditional non-additivity; not a causal or population intervention effect",
            "peak_definition": "argmax checkpoint-replayed fitted physical beta per strain",
            "local_peak_definition": "argmax observed incidence per strain; display-only selection",
            "top_k": int(top_k), "matrix_k": int(matrix_k), "surface_grid_size": int(surface_grid_size), "local_radius": int(local_radius),
            "top_by_strain": {k: [_label(x)[2] for x in v] for k, v in top_by_strain.items()}}
        _validate_extended_policy(manifest)
        _json(root / "manifest.json", manifest)
        _json(root / "SUCCESS.json", {"schema": "hong_kong_beta_weather_shap_extended_success/v1", "status": "success",
            "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": _inventory(root)})
    except BaseException:
        raise
    return root
