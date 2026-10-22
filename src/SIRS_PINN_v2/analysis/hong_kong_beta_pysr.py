"""Constrained PySR approximation of checkpoint-replayed Hong Kong beta.

This module consumes the validated beta interpretation handoff and a validated
weather-only SHAP artifact. It fits one compact symbolic model per strain to
fitted physical beta using only the selected weekly-mean weather/lag features.
Incidence, calendar basis and future/holdout observations are never predictors.
The result is an association-level symbolic approximation, not a causal law.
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

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError,
    load_beta_interpretation_inputs,
    verify_beta_interpretation_handoff,
)

STRAINS = ("H1", "H3", "B")
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")
LAGS = (4, 3, 2, 1)
BINARY_OPERATORS = ("+", "-", "*", "/")
UNARY_OPERATORS = ("square", "tanh", "sin", "cos")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    temporary.replace(path)


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    total = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - yhat) ** 2) / total) if total > 0.0 else float("nan")


def _select_best(equations: pd.DataFrame) -> tuple[pd.Series, int]:
    if equations.empty:
        raise BetaInterpretationContractError("PySR returned an empty equation table")
    if "score" in equations.columns and equations["score"].notna().any():
        index = int(equations["score"].astype(float).idxmax())
    else:
        index = int(equations["loss"].astype(float).idxmin())
    return equations.loc[index], index


def _load_shap_summary(shap_dir: Path, *, expected_handoff: Path) -> pd.DataFrame:
    success_path = shap_dir / "SUCCESS.json"
    manifest_path = shap_dir / "manifest.json"
    summary_path = shap_dir / "shap_summary.csv"
    for path in (success_path, manifest_path, summary_path):
        if not path.is_file():
            raise BetaInterpretationContractError(f"SHAP artifact missing: {path}")
    try:
        success = json.loads(success_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BetaInterpretationContractError(f"cannot load SHAP artifact metadata: {error}") from error
    if success.get("status") != "success" or success.get("success_written_last") is not True:
        raise BetaInterpretationContractError("SHAP artifact success marker failed")
    if manifest.get("schema") != "hong_kong_beta_weather_shap/v1":
        raise BetaInterpretationContractError("SHAP artifact schema mismatch")
    if manifest.get("incidence_used_as_predictor") is not False:
        raise BetaInterpretationContractError("SHAP artifact permits incidence predictor")
    if manifest.get("future_or_holdout_incidence_allowed") is not False:
        raise BetaInterpretationContractError("SHAP artifact permits future/holdout incidence")
    if Path(str(manifest.get("source_handoff"))).resolve() != expected_handoff.resolve():
        raise BetaInterpretationContractError("SHAP artifact belongs to a different interpretation handoff")
    try:
        summary = pd.read_csv(summary_path)
    except (OSError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load SHAP summary: {error}") from error
    required = {"strain", "lag_week", "feature", "mean_abs_shap", "global_share"}
    if not required.issubset(summary.columns):
        raise BetaInterpretationContractError("SHAP summary columns are incomplete")
    return summary


def _feature_name(feature: str, lag: int) -> str:
    # PySR variable names are deliberately explicit and machine-readable.
    return f"{feature.replace('_mean', '')}_L{int(lag)}"


def _select_features(summary: pd.DataFrame, strain: str, top_k: int) -> list[tuple[str, int]]:
    subset = summary[summary["strain"] == strain].copy()
    subset["mean_abs_shap"] = subset["mean_abs_shap"].astype(float)
    subset = subset.sort_values("mean_abs_shap", ascending=False)
    selected: list[tuple[str, int]] = []
    for _, row in subset.iterrows():
        key = (str(row["feature"]), int(row["lag_week"]))
        if key not in selected:
            selected.append(key)
        if len(selected) >= top_k:
            break
    if len(selected) < 2:
        raise BetaInterpretationContractError(f"not enough SHAP-selected features for {strain}")
    return selected


def _build_predictors(weather: np.ndarray, selected: list[tuple[str, int]]) -> pd.DataFrame:
    columns: dict[str, np.ndarray] = {}
    feature_index = {feature: index for index, feature in enumerate(FEATURES)}
    lag_index = {lag: index for index, lag in enumerate(LAGS)}
    for feature, lag in selected:
        if feature not in feature_index or lag not in lag_index:
            raise BetaInterpretationContractError(f"SHAP feature is outside weekly_mean contract: {feature}, lag={lag}")
        columns[_feature_name(feature, lag)] = np.asarray(weather)[:, lag_index[lag], feature_index[feature]]
    return pd.DataFrame(columns)


def _build_model(output_directory: Path, *, niterations: int, maxsize: int, populations: int = 10, seed: int):
    try:
        from pysr import PySRRegressor
    except Exception as error:  # pragma: no cover - environment-specific
        raise BetaInterpretationContractError(f"PySR import failed: {error}") from error
    return PySRRegressor(
        niterations=int(niterations),
        binary_operators=list(BINARY_OPERATORS),
        unary_operators=list(UNARY_OPERATORS),
        maxsize=int(maxsize),
        populations=int(populations),
        model_selection="best",
        elementwise_loss="loss(x, y) = (x - y)^2",
        random_state=int(seed),
        deterministic=True,
        parallelism="serial",
        progress=False,
        verbosity=0,
        output_directory=str(output_directory),
    )


def _block_metrics(y: np.ndarray, yhat: np.ndarray, n_blocks: int = 3) -> list[dict[str, Any]]:
    n = len(y)
    rows: list[dict[str, Any]] = []
    for block in range(n_blocks):
        start = block * n // n_blocks
        end = (block + 1) * n // n_blocks if block < n_blocks - 1 else n
        rows.append({"block": block, "start": start, "end": end, "n": end - start,
                     "r2": _r2(y[start:end], yhat[start:end]),
                     "rmse": float(np.sqrt(np.mean((y[start:end] - yhat[start:end]) ** 2)))})
    return rows


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    names = ["best_equations.csv", "equations.csv", "block_metrics.csv", "selected_features.csv", "manifest.json"]
    return {name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size} for name in names}


def build_pysr_artifact(
    *, run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path,
    handoff_dir: str | Path, shap_dir: str | Path, output_dir: str | Path,
    top_k: int = 6, niterations: int = 80, maxsize: int = 18, populations: int = 10, seed: int = 0,
) -> Path:
    handoff = Path(handoff_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    shap_summary = _load_shap_summary(shap_root, expected_handoff=handoff)

    root = Path(output_dir)
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite PySR directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    pysr_runs = root / "pysr_runs"
    pysr_runs.mkdir()
    all_equations: list[pd.DataFrame] = []
    best_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    try:
        for strain_index, strain in enumerate(STRAINS):
            selected = _select_features(shap_summary, strain, top_k)
            X = _build_predictors(inputs.weather, selected)
            y = np.asarray(inputs.beta[:, strain_index], dtype=float)
            X.to_csv(root / f"input_{strain}.csv", index=False)
            for rank, (feature, lag) in enumerate(selected, start=1):
                selected_rows.append({"strain": strain, "rank": rank, "feature": feature, "lag_week": lag,
                                     "variable": _feature_name(feature, lag)})
            model = _build_model(pysr_runs / strain, niterations=niterations, maxsize=maxsize, populations=populations, seed=seed + strain_index)
            model.fit(X.values, y, variable_names=list(X.columns))
            equations = model.equations_.copy()
            equations.insert(0, "strain", strain)
            all_equations.append(equations)
            best, best_index = _select_best(model.equations_)
            yhat = np.asarray(model.predict(X.values, index=best_index), dtype=float)
            equation = str(best["equation"])
            best_rows.append({"strain": strain, "n": len(y), "selected_features": "|".join(X.columns),
                              "complexity": int(best["complexity"]), "loss": float(best["loss"]),
                              "r2_full": _r2(y, yhat), "equation": equation})
            for row in _block_metrics(y, yhat):
                block_rows.append({"strain": strain, **row})
            print(f"[{strain}] beta = {equation} | R2={_r2(y, yhat):.4f} | complexity={int(best['complexity'])}")
        equations_df = pd.concat(all_equations, ignore_index=True)
        equations_df.to_csv(root / "equations.csv", index=False)
        _write_csv(root / "best_equations.csv", best_rows,
                   ["strain", "n", "selected_features", "complexity", "loss", "r2_full", "equation"])
        _write_csv(root / "block_metrics.csv", block_rows, ["strain", "block", "start", "end", "n", "r2", "rmse"])
        _write_csv(root / "selected_features.csv", selected_rows, ["strain", "rank", "feature", "lag_week", "variable"])
        manifest = {
            "schema": "hong_kong_beta_weather_pysr/v1",
            "created_at_utc": _utc(),
            "source_handoff": str(handoff),
            "source_run": str(inputs.source_run),
            "source_diagnostics": str(inputs.diagnostics_dir),
            "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
            "source_shap": str(shap_root),
            "source_shap_success_sha256": _sha256(shap_root / "SUCCESS.json"),
            "model_class": inputs.metadata["model_class"],
            "target": "checkpoint-replayed positive physical beta per day",
            "predictors": "top SHAP-selected weekly_mean weather lag variables only",
            "incidence_used_as_predictor": False,
            "future_or_holdout_incidence_allowed": False,
            "calendar_basis_used_as_predictor": False,
            "binary_operators": list(BINARY_OPERATORS),
            "unary_operators": list(UNARY_OPERATORS),
            "top_k_per_strain": int(top_k),
            "niterations": int(niterations),
            "maxsize": int(maxsize),
            "populations": int(populations),
            "seed": int(seed),
            "forecast_claim_authorized": False,
            "causal_claim_authorized": False,
            "interpretation": "candidate symbolic approximation / association for fitted beta only",
        }
        _atomic_json(root / "manifest.json", manifest)
        _atomic_json(root / "SUCCESS.json", {
            "schema": "hong_kong_beta_weather_pysr_success/v1",
            "status": "success",
            "success_written_last": True,
            "completed_at_utc": _utc(),
            "artifact_inventory": _inventory(root),
        })
    except BaseException:
        raise
    return root
