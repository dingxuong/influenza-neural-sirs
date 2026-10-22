"""Predeclared compact PySR surrogates for the frozen Hong Kong beta handoff.

This version separates two estimands that were conflated by the first PySR run:
(1) the weather pathway raw logit, and (2) the full calendar-aware raw logit.
Neither route uses incidence, future observations, or free time forcing. The
outputs are candidate symbolic approximations of a fitted network, not causal
laws or forecast validation.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError, load_beta_interpretation_inputs,
    verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.analysis.hong_kong_beta_shap import _load_model
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr import _load_shap_summary, _r2, _select_best

STRAINS = ("H1", "H3", "B")
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")
LAGS = (4, 3, 2, 1)
BINARY_OPERATORS = ("+", "-", "*", "/")
WEATHER_UNARY_OPERATORS = ("square", "tanh")
CALENDAR_UNARY_OPERATORS = ("square", "tanh")
NITERATIONS = 220
POPULATIONS = 24
MAXSIZE = 26


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(payload); temp = Path(handle.name)
    temp.replace(path)


def _csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader(); writer.writerows(rows); temp = Path(handle.name)
    temp.replace(path)


def _calendar_basis(dates: np.ndarray) -> np.ndarray:
    day = pd.to_datetime(np.asarray(dates, dtype=str)).dayofyear.to_numpy(dtype=float)
    phase = 2.0 * np.pi * day / 365.2425
    return np.column_stack([np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase)])


def _feature_name(feature: str, lag: int) -> str:
    return f"{feature.replace('_mean', '')}_L{int(lag)}"


def _weather_frame(weather: np.ndarray) -> pd.DataFrame:
    array = np.asarray(weather, dtype=float)
    if array.ndim != 3 or array.shape[1:] != (4, 7):
        raise BetaInterpretationContractError("PySR v2 weather representation mismatch")
    return pd.DataFrame({
        _feature_name(feature, lag): array[:, lag_index, feature_index]
        for lag_index, lag in enumerate(LAGS)
        for feature_index, feature in enumerate(FEATURES)
    })


def _block_metrics(y: np.ndarray, yhat: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in range(3):
        start = block * len(y) // 3
        end = (block + 1) * len(y) // 3 if block < 2 else len(y)
        rows.append({"block": block + 1, "start": start, "end": end, "n": end - start,
                     "r2": _r2(y[start:end], yhat[start:end]),
                     "rmse": float(np.sqrt(np.mean((y[start:end] - yhat[start:end]) ** 2)))})
    return rows


def _make_model(output: Path, *, seed: int, unary: tuple[str, ...], niterations: int,
                populations: int, maxsize: int):
    try:
        from pysr import PySRRegressor
    except Exception as error:  # pragma: no cover
        raise BetaInterpretationContractError(f"PySR import failed: {error}") from error
    return PySRRegressor(
        niterations=int(niterations), populations=int(populations), maxsize=int(maxsize),
        binary_operators=list(BINARY_OPERATORS), unary_operators=list(unary),
        model_selection="best", elementwise_loss="loss(x, y) = (x - y)^2",
        random_state=int(seed), deterministic=True, parallelism="serial",
        progress=True, verbosity=0, output_directory=str(output),
    )



def _derive_logit_targets(model: torch.nn.Module, weather: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replay M1 once and return ``eta_total`` and ``eta_weather`` targets."""
    array = np.asarray(weather, dtype=float)
    if array.ndim != 3 or array.shape[1:] != (4, 7):
        raise BetaInterpretationContractError("PySR v2 target replay expects weather shape (T,4,7)")
    with torch.no_grad():
        raw_total, _ = model(torch.as_tensor(np.array(array, dtype=np.float64, copy=True), dtype=torch.float64))
        total = raw_total.detach().cpu().numpy().astype(float, copy=False)
        if hasattr(model, "calendar_raw_logits"):
            calendar = model.calendar_raw_logits().detach().cpu().numpy().astype(float, copy=False)
            if calendar.shape != total.shape:
                raise BetaInterpretationContractError("calendar logit shape does not match total logit shape")
            weather_eta = total - calendar
        else:
            weather_eta = total.copy()
    if total.shape != (len(array), 3) or not np.isfinite(total).all() or not np.isfinite(weather_eta).all():
        raise BetaInterpretationContractError("non-finite or malformed PySR logit target")
    return total, weather_eta


def _route_frames(weather: np.ndarray, dates: np.ndarray) -> dict[str, pd.DataFrame]:
    weather_frame = _weather_frame(weather)
    calendar = _calendar_basis(dates)
    calendar_frame = pd.DataFrame(calendar, columns=["cal_sin1", "cal_cos1", "cal_sin2", "cal_cos2"])
    return {
        "weather_eta": weather_frame,
        "calendar_eta": pd.concat([weather_frame, calendar_frame], axis=1),
    }


def prepare_pysr_v2_inputs(*, run_dir: str | Path, diagnostics_dir: str | Path,
                            dataset_dir: str | Path, handoff_dir: str | Path,
                            shap_dir: str | Path) -> dict[str, Any]:
    """Validate and prepare the six PySR v2 datasets without importing Julia."""
    handoff = Path(handoff_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    _load_shap_summary(shap_root, expected_handoff=handoff)
    model, checkpoint = _load_model(inputs.source_run)
    total, weather_eta = _derive_logit_targets(model, inputs.weather)
    frames = _route_frames(inputs.weather, inputs.dates)
    return {
        "inputs": inputs, "checkpoint": checkpoint, "frames": frames,
        "eta_total": total, "eta_weather": weather_eta,
    }

def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SUCCESS.json":
            records[str(path.relative_to(root)).replace("\\", "/")] = {
                "sha256": _sha256(path), "size_bytes": path.stat().st_size}
    return records


def build_pysr_v2_artifact(*, run_dir: str | Path, diagnostics_dir: str | Path,
                            dataset_dir: str | Path, handoff_dir: str | Path,
                            shap_dir: str | Path, output_dir: str | Path,
                            niterations: int = NITERATIONS, populations: int = POPULATIONS,
                            maxsize: int = MAXSIZE, seed: int = 0) -> Path:
    if niterations < 100 or populations < 8 or maxsize < 15:
        raise BetaInterpretationContractError("PySR v2 search budget is below the predeclared minimum")
    handoff = Path(handoff_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    prepared = prepare_pysr_v2_inputs(run_dir=run_dir, diagnostics_dir=diagnostics_dir,
                                      dataset_dir=dataset_dir, handoff_dir=handoff, shap_dir=shap_root)
    inputs = prepared["inputs"]
    checkpoint = prepared["checkpoint"]
    frames = prepared["frames"]
    weather_frame = frames["weather_eta"]
    calendar_frame = frames["calendar_eta"]
    raw_total = prepared["eta_total"]
    raw_weather = prepared["eta_weather"]
    root = Path(output_dir).resolve()
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite PySR v2 directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    (root / "pysr_runs").mkdir()
    all_equations: list[pd.DataFrame] = []
    best_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    try:
        for si, strain in enumerate(STRAINS):
            # Route W8: all weather lags -> weather pathway raw logit.
            routes = [("weather_eta", weather_frame, raw_weather[:, si], WEATHER_UNARY_OPERATORS),
                      ("calendar_eta", calendar_frame, raw_total[:, si], CALENDAR_UNARY_OPERATORS)]
            for route, X, y, unary in routes:
                target = "weather pathway raw logit eta_weather" if route == "weather_eta" else "full calendar-aware raw logit eta_total"
                model_dir = root / "pysr_runs" / f"{route}_{strain}"
                symbolic = _make_model(model_dir, seed=seed + si + (0 if route == "weather_eta" else 100),
                                        unary=unary, niterations=niterations, populations=populations, maxsize=maxsize)
                symbolic.fit(X.to_numpy(dtype=float), np.asarray(y, dtype=float), variable_names=list(X.columns))
                equations = symbolic.equations_.copy(); equations.insert(0, "route", route); equations.insert(1, "strain", strain)
                all_equations.append(equations)
                best, best_index = _select_best(symbolic.equations_)
                yhat = np.asarray(symbolic.predict(X.to_numpy(dtype=float), index=best_index), dtype=float)
                best_rows.append({"route": route, "strain": strain, "target": target, "n": len(y),
                    "n_predictors": X.shape[1], "complexity": int(best["complexity"]), "loss": float(best["loss"]),
                    "r2_full": _r2(y, yhat), "equation": str(best["equation"])})
                for row in _block_metrics(np.asarray(y), yhat):
                    block_rows.append({"route": route, "strain": strain, **row})
                print(f"[{route}/{strain}] R2={_r2(y, yhat):.4f} complexity={int(best['complexity'])}: {best['equation']}")
                X.to_csv(root / f"input_{route}_{strain}.csv", index=False)
        pd.concat(all_equations, ignore_index=True).to_csv(root / "equations.csv", index=False)
        _csv(root / "best_equations.csv", best_rows,
             ["route", "strain", "target", "n", "n_predictors", "complexity", "loss", "r2_full", "equation"])
        _csv(root / "block_metrics.csv", block_rows, ["route", "strain", "block", "start", "end", "n", "r2", "rmse"])
        manifest = {"schema": "hong_kong_beta_pysr/v2", "created_at_utc": _utc(),
            "source_handoff": str(handoff), "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
            "source_shap": str(shap_root), "source_shap_success_sha256": _sha256(shap_root / "SUCCESS.json"),
            "source_run": str(inputs.source_run), "model_class": checkpoint.get("model_class"),
            "routes": {"weather_eta": "all 28 weather lag variables -> eta_weather",
                       "calendar_eta": "all 28 weather lag variables + four fixed annual basis terms -> eta_total"},
            "targets": ["weather pathway raw logit eta_weather", "full calendar-aware raw logit eta_total"],
            "predictors": "weather-only weekly_mean lag variables; calendar route adds fixed date-only annual basis",
            "calendar_basis_used_as_predictor": True, "incidence_used_as_predictor": False,
            "future_or_holdout_incidence_allowed": False, "forecast_claim_authorized": False,
            "causal_claim_authorized": False, "binary_operators": list(BINARY_OPERATORS),
            "weather_unary_operators": list(WEATHER_UNARY_OPERATORS), "calendar_unary_operators": list(CALENDAR_UNARY_OPERATORS),
            "niterations": int(niterations), "populations": int(populations), "maxsize": int(maxsize), "seed": int(seed),
            "interpretation": "candidate symbolic approximation / association for the fitted network; not causal and not forecast validation",
            "selection_note": "select equations by PySR Pareto/model-selection output; report full series and descriptive contiguous blocks",
            "source_shap_top_features_loaded_for_audit_only": True,
            "shap_summary_source_sha256": _sha256(shap_root / "shap_summary.csv")}
        _json(root / "manifest.json", manifest)
        _json(root / "SUCCESS.json", {"schema": "hong_kong_beta_pysr_success/v2", "status": "success",
            "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": _inventory(root)})
    except BaseException:
        raise
    return root
