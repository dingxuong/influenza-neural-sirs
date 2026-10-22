"""Mechanism-rich PySR v3 surrogates for the frozen Hong Kong beta handoff.

This is an independent follow-up to the compact v2 run.  It deliberately keeps
v2 immutable and expands the candidate library so that nested nonlinear forms
(exp/sin/cos/tanh/polynomial/absolute-value) can be inspected.  The formulas
remain symbolic approximations to a fitted network, not causal laws.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping

import numpy as np
import pandas as pd

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError, verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr import _r2, _select_best
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v2 import (
    STRAINS, prepare_pysr_v2_inputs,
)

BINARY_OPERATORS = ("+", "-", "*", "/")
# All inputs are standardized.  The explicit exp/sin/cos operators are included
# for mechanism discovery; tanh/polynomial/abs provide bounded and threshold-like
# alternatives.  No time or incidence variable is introduced.
MECHANISTIC_UNARY_OPERATORS = ("exp", "sin", "cos", "tanh", "square", "cube", "abs")
NITERATIONS = 260
POPULATIONS = 24
MAXSIZE = 32
ROUTES = ("weather_eta", "calendar_eta")
UNARY_TOKENS = tuple(f"{name}(" for name in MECHANISTIC_UNARY_OPERATORS)
SELECTION_FIELDS = [
    "route", "strain", "target", "selection", "available", "equation_index", "equation",
    "r2_full", "rmse_full", "loss", "finite_prediction", "complexity", "n_unary_types",
    "n_weather_terms", "n_binary_tokens", "is_nested_nonlinear", "uses_exp", "uses_sin",
    "uses_cos", "uses_tanh", "uses_polynomial", "uses_abs",
]
BLOCK_FIELDS = ["route", "strain", "selection", "block", "start", "end", "n", "r2", "rmse"]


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
        handle.write(payload)
        temp = Path(handle.name)
    temp.replace(path)


def _csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        temp = Path(handle.name)
    temp.replace(path)


def _block_metrics(y: np.ndarray, yhat: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in range(3):
        start = block * len(y) // 3
        end = (block + 1) * len(y) // 3 if block < 2 else len(y)
        rows.append({
            "block": block + 1, "start": start, "end": end, "n": end - start,
            "r2": _r2(y[start:end], yhat[start:end]),
            "rmse": float(np.sqrt(np.mean((y[start:end] - yhat[start:end]) ** 2))),
        })
    return rows


def _make_model(output: Path, *, seed: int, niterations: int, populations: int, maxsize: int):
    try:
        from pysr import PySRRegressor
    except Exception as error:  # pragma: no cover
        raise BetaInterpretationContractError(f"PySR import failed: {error}") from error
    return PySRRegressor(
        niterations=int(niterations), populations=int(populations), maxsize=int(maxsize),
        binary_operators=list(BINARY_OPERATORS),
        unary_operators=list(MECHANISTIC_UNARY_OPERATORS),
        model_selection="best", elementwise_loss="loss(x, y) = (x - y)^2",
        random_state=int(seed), deterministic=True, parallelism="serial",
        progress=True, verbosity=0, output_directory=str(output),
    )


def _equation_text(row: Mapping[str, Any]) -> str:
    return str(row.get("equation", ""))


def _richness(equation: str, complexity: int) -> dict[str, Any]:
    text = equation.replace(" ", "")
    used = {name: (f"{name}(" in text) for name in MECHANISTIC_UNARY_OPERATORS}
    n_unary = sum(used.values())
    n_features = len(re.findall(r"[A-Za-z][A-Za-z0-9_]*_L[1-4]", equation))
    n_binary = sum(text.count(op) for op in ("+", "-", "*", "/"))
    return {
        "uses_exp": used["exp"], "uses_sin": used["sin"], "uses_cos": used["cos"],
        "uses_tanh": used["tanh"], "uses_polynomial": used["square"] or used["cube"],
        "uses_abs": used["abs"], "n_unary_types": n_unary,
        "n_weather_terms": n_features, "n_binary_tokens": n_binary,
        "is_nested_nonlinear": bool(n_unary >= 1 and n_binary >= 2),
        "complexity": int(complexity),
    }


def _evaluate_candidates(symbolic: Any, X: pd.DataFrame, y: np.ndarray, route: str, strain: str) -> pd.DataFrame:
    equations = symbolic.equations_.copy().reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for index, equation in equations.iterrows():
        try:
            yhat = np.asarray(symbolic.predict(X.to_numpy(dtype=float), index=int(index)), dtype=float)
            r2_full = _r2(y, yhat)
            rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
            finite = bool(np.isfinite(yhat).all())
        except Exception:
            yhat = np.full_like(y, np.nan, dtype=float)
            r2_full, rmse, finite = float("nan"), float("nan"), False
        text = _equation_text(equation)
        row = {
            "route": route, "strain": strain, "equation_index": int(index),
            "equation": text, "loss": float(equation["loss"]),
            "r2_full": float(r2_full), "rmse_full": rmse, "finite_prediction": finite,
        }
        row.update(_richness(text, int(equation["complexity"])))
        rows.append(row)
    return pd.DataFrame(rows)


def _select_rows(candidates: pd.DataFrame, symbolic: Any) -> list[dict[str, Any]]:
    valid = candidates[candidates["finite_prediction"] & np.isfinite(candidates["r2_full"])].copy()
    if valid.empty:
        raise BetaInterpretationContractError("PySR v3 produced no finite candidate predictions")
    _, best_index = _select_best(symbolic.equations_)
    selections: list[dict[str, Any]] = []
    for kind, subset in (
        ("pysr_best", valid[valid.equation_index == int(best_index)]),
        ("best_r2", valid.sort_values(["r2_full", "complexity"], ascending=[False, True]).head(1)),
        ("mechanism_rich", valid[(valid["is_nested_nonlinear"] | (valid["n_unary_types"] >= 2)) & (valid["complexity"] >= 9)]
            .sort_values(["r2_full", "complexity"], ascending=[False, True]).head(1)),
    ):
        if subset.empty:
            # Keep the contract explicit: if the library did not discover a
            # rich candidate, record that fact rather than relabeling a simple
            # expression as mechanistic.
            if kind == "mechanism_rich":
                selections.append({"selection": kind, "available": False})
                continue
            raise BetaInterpretationContractError(f"missing required PySR v3 selection: {kind}")
        row = subset.iloc[0].to_dict()
        row["selection"] = kind
        row["available"] = True
        selections.append(row)
    return selections


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SUCCESS.json":
            records[str(path.relative_to(root)).replace("\\", "/")] = {
                "sha256": _sha256(path), "size_bytes": path.stat().st_size,
            }
    return records


def build_pysr_v3_artifact(*, run_dir: str | Path, diagnostics_dir: str | Path,
                            dataset_dir: str | Path, handoff_dir: str | Path,
                            shap_dir: str | Path, output_dir: str | Path,
                            niterations: int = NITERATIONS, populations: int = POPULATIONS,
                            maxsize: int = MAXSIZE, seed: int = 0) -> Path:
    if niterations < 120 or populations < 8 or maxsize < 20:
        raise BetaInterpretationContractError("PySR v3 search budget is below the predeclared minimum")
    handoff = Path(handoff_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    prepared = prepare_pysr_v2_inputs(run_dir=run_dir, diagnostics_dir=diagnostics_dir,
                                      dataset_dir=dataset_dir, handoff_dir=handoff, shap_dir=shap_root)
    root = Path(output_dir).resolve()
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite PySR v3 directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    (root / "pysr_runs").mkdir()
    all_equations: list[pd.DataFrame] = []
    all_candidates: list[pd.DataFrame] = []
    selections: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    frames = prepared["frames"]
    targets = {"weather_eta": prepared["eta_weather"], "calendar_eta": prepared["eta_total"]}
    try:
        for si, strain in enumerate(STRAINS):
            for route in ROUTES:
                X = frames[route]
                y = np.asarray(targets[route][:, si], dtype=float)
                model_dir = root / "pysr_runs" / f"{route}_{strain}"
                symbolic = _make_model(model_dir, seed=seed + si + (0 if route == "weather_eta" else 100),
                                        niterations=niterations, populations=populations, maxsize=maxsize)
                symbolic.fit(X.to_numpy(dtype=float), y, variable_names=list(X.columns))
                equations = symbolic.equations_.copy()
                equations.insert(0, "route", route)
                equations.insert(1, "strain", strain)
                all_equations.append(equations)
                candidates = _evaluate_candidates(symbolic, X, y, route, strain)
                all_candidates.append(candidates)
                selected = _select_rows(candidates, symbolic)
                for row in selected:
                    row.update({"target": "eta_weather" if route == "weather_eta" else "eta_total"})
                    selections.append(row)
                    if row.get("available"):
                        index = int(row["equation_index"])
                        yhat = np.asarray(symbolic.predict(X.to_numpy(dtype=float), index=index), dtype=float)
                        for block in _block_metrics(y, yhat):
                            block_rows.append({"route": route, "strain": strain, **block,
                                               "selection": row["selection"]})
                best = next(row for row in selected if row["selection"] == "pysr_best")
                print(f"[{route}/{strain}] PySR-best R2={best['r2_full']:.4f} complexity={int(best['complexity'])}: {best['equation']}")
                X.to_csv(root / f"input_{route}_{strain}.csv", index=False)
        pd.concat(all_equations, ignore_index=True).to_csv(root / "equations.csv", index=False)
        pd.concat(all_candidates, ignore_index=True).to_csv(root / "candidate_metrics.csv", index=False)
        _csv(root / "selection_summary.csv", selections, SELECTION_FIELDS)
        _csv(root / "block_metrics.csv", block_rows, BLOCK_FIELDS)
        manifest = {
            "schema": "hong_kong_beta_pysr/v3_mechanism_rich",
            "created_at_utc": _utc(),
            "source_handoff": str(handoff),
            "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
            "source_shap": str(shap_root),
            "source_shap_success_sha256": _sha256(shap_root / "SUCCESS.json"),
            "source_run": str(prepared["inputs"].source_run),
            "routes": {"weather_eta": "28 weather lag variables -> eta_weather",
                       "calendar_eta": "28 weather lag variables + four fixed annual basis terms -> eta_total"},
            "operators": {"binary": list(BINARY_OPERATORS), "unary": list(MECHANISTIC_UNARY_OPERATORS)},
            "niterations": int(niterations), "populations": int(populations), "maxsize": int(maxsize), "seed": int(seed),
            "selection_policy": {
                "pysr_best": "PySR model_selection=best",
                "best_r2": "highest finite in-sample R2 among Pareto candidates",
                "mechanism_rich": "highest finite R2 among candidates with nested nonlinear structure or >=2 unary types and complexity>=9; unavailable is recorded explicitly",
            },
            "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
            "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "interpretation": "candidate symbolic approximations / attribution hypotheses for the fitted network; not causal laws and not forecast validation",
            "source_shap_top_features_loaded_for_audit_only": True,
            "shap_summary_source_sha256": _sha256(shap_root / "shap_summary.csv"),
        }
        _json(root / "manifest.json", manifest)
        _json(root / "SUCCESS.json", {"schema": "hong_kong_beta_pysr_success/v3_mechanism_rich", "status": "success",
            "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": _inventory(root)})
    except BaseException:
        raise
    return root


def _load_completed_symbolic_model(run_root: Path) -> Any:
    """Load exactly one completed PySR checkpoint without launching a new search."""
    checkpoints = sorted(run_root.glob("*/checkpoint.pkl"))
    if len(checkpoints) != 1:
        raise BetaInterpretationContractError(
            f"expected exactly one completed PySR checkpoint under {run_root}; found {len(checkpoints)}"
        )
    try:
        from pysr import PySRRegressor
    except Exception as error:  # pragma: no cover - environment dependent
        raise BetaInterpretationContractError(f"PySR import failed during recovery: {error}") from error
    try:
        return PySRRegressor.from_file(run_directory=checkpoints[0].parent)
    except Exception as error:  # pragma: no cover - backend dependent
        raise BetaInterpretationContractError(
            f"could not reload completed PySR checkpoint {checkpoints[0]}: {error}"
        ) from error


def _verify_recovery_inputs(root: Path, frames: Mapping[str, pd.DataFrame]) -> None:
    """Fail closed unless persisted inputs exactly match the frozen handoff replay."""
    for route in ROUTES:
        expected = frames[route]
        for strain in STRAINS:
            path = root / f"input_{route}_{strain}.csv"
            if not path.is_file():
                raise BetaInterpretationContractError(f"missing persisted PySR v3 input: {path.name}")
            observed = pd.read_csv(path)
            if list(observed.columns) != list(expected.columns) or observed.shape != expected.shape:
                raise BetaInterpretationContractError(f"persisted input schema mismatch: {path.name}")
            if not np.allclose(observed.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=0.0, atol=1e-12):
                raise BetaInterpretationContractError(f"persisted input values mismatch: {path.name}")


def _verify_checkpoint_equations(symbolic: Any, candidates: pd.DataFrame, route: str, strain: str) -> None:
    """Ensure recovery selects the exact Pareto candidates produced by the original search."""
    equations = symbolic.equations_.copy().reset_index(drop=True)
    expected = candidates.sort_values("equation_index").reset_index(drop=True)
    if len(equations) != len(expected):
        raise BetaInterpretationContractError(
            f"checkpoint candidate count mismatch for {route}/{strain}: {len(equations)} != {len(expected)}"
        )
    for index, row in equations.iterrows():
        saved = expected.iloc[index]
        if int(saved["equation_index"]) != int(index) or _equation_text(row) != str(saved["equation"]):
            raise BetaInterpretationContractError(f"checkpoint equation mismatch for {route}/{strain} index {index}")


def _v3_manifest(*, handoff: Path, shap_root: Path, prepared: Mapping[str, Any],
                 niterations: int, populations: int, maxsize: int, seed: int,
                 recovered: bool) -> dict[str, Any]:
    return {
        "schema": "hong_kong_beta_pysr/v3_mechanism_rich",
        "created_at_utc": _utc(),
        "source_handoff": str(handoff),
        "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
        "source_shap": str(shap_root),
        "source_shap_success_sha256": _sha256(shap_root / "SUCCESS.json"),
        "source_run": str(prepared["inputs"].source_run),
        "routes": {"weather_eta": "28 weather lag variables -> eta_weather",
                   "calendar_eta": "28 weather lag variables + four fixed annual basis terms -> eta_total"},
        "operators": {"binary": list(BINARY_OPERATORS), "unary": list(MECHANISTIC_UNARY_OPERATORS)},
        "niterations": int(niterations), "populations": int(populations), "maxsize": int(maxsize), "seed": int(seed),
        "selection_policy": {
            "pysr_best": "PySR model_selection=best",
            "best_r2": "highest finite in-sample R2 among Pareto candidates",
            "mechanism_rich": "highest finite R2 among candidates with nested nonlinear structure or >=2 unary types and complexity>=9; unavailable is recorded explicitly",
        },
        "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
        "forecast_claim_authorized": False, "causal_claim_authorized": False,
        "interpretation": "candidate symbolic approximations / attribution hypotheses for the fitted network; not causal laws and not forecast validation",
        "source_shap_top_features_loaded_for_audit_only": True,
        "shap_summary_source_sha256": _sha256(shap_root / "shap_summary.csv"),
        "recovered_from_completed_pysr_checkpoints": bool(recovered),
        "original_search_reexecuted": False if recovered else True,
    }


def finalize_partial_pysr_v3_artifact(*, run_dir: str | Path, diagnostics_dir: str | Path,
                                       dataset_dir: str | Path, handoff_dir: str | Path,
                                       shap_dir: str | Path, output_dir: str | Path,
                                       niterations: int = NITERATIONS, populations: int = POPULATIONS,
                                       maxsize: int = MAXSIZE, seed: int = 0) -> Path:
    """Finalize a v3 run that completed all searches but failed before its CSV summary.

    This function never calls ``fit``.  It reloads each completed checkpoint, verifies
    it against the persisted Pareto table and frozen input replay, regenerates only the
    deterministic summary/block files, and writes SUCCESS last.
    """
    handoff = Path(handoff_dir).resolve(strict=True)
    shap_root = Path(shap_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    root = Path(output_dir).resolve(strict=True)
    if (root / "SUCCESS.json").exists():
        raise BetaInterpretationContractError(f"refusing to recover an already-successful PySR v3 artifact: {root}")
    required = [root / "candidate_metrics.csv", root / "equations.csv", root / "pysr_runs"]
    missing = [str(path.name) for path in required if not path.exists()]
    if missing:
        raise BetaInterpretationContractError(f"partial PySR v3 artifact is incomplete; cannot recover: {missing}")
    for name in ("selection_summary.csv", "block_metrics.csv", "manifest.json"):
        if (root / name).exists():
            raise BetaInterpretationContractError(f"refusing to overwrite pre-existing finalization file: {name}")

    prepared = prepare_pysr_v2_inputs(run_dir=run_dir, diagnostics_dir=diagnostics_dir,
                                      dataset_dir=dataset_dir, handoff_dir=handoff, shap_dir=shap_root)
    frames = prepared["frames"]
    _verify_recovery_inputs(root, frames)
    candidates_all = pd.read_csv(root / "candidate_metrics.csv")
    expected_pairs = {(route, strain) for route in ROUTES for strain in STRAINS}
    observed_pairs = set(zip(candidates_all["route"], candidates_all["strain"]))
    if observed_pairs != expected_pairs:
        raise BetaInterpretationContractError("partial candidate metrics do not cover every route×strain")

    targets = {"weather_eta": prepared["eta_weather"], "calendar_eta": prepared["eta_total"]}
    selections: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for si, strain in enumerate(STRAINS):
        for route in ROUTES:
            X = frames[route]
            y = np.asarray(targets[route][:, si], dtype=float)
            candidates = candidates_all[(candidates_all.route == route) & (candidates_all.strain == strain)].copy()
            if candidates.empty:
                raise BetaInterpretationContractError(f"missing candidate metrics for {route}/{strain}")
            symbolic = _load_completed_symbolic_model(root / "pysr_runs" / f"{route}_{strain}")
            _verify_checkpoint_equations(symbolic, candidates, route, strain)
            for row in _select_rows(candidates, symbolic):
                row.update({"target": "eta_weather" if route == "weather_eta" else "eta_total"})
                selections.append(row)
                if row.get("available"):
                    index = int(row["equation_index"])
                    yhat = np.asarray(symbolic.predict(X.to_numpy(dtype=float), index=index), dtype=float)
                    if yhat.shape != y.shape or not np.isfinite(yhat).all():
                        raise BetaInterpretationContractError(f"non-finite or wrong-shape recovered prediction for {route}/{strain}")
                    if not np.isclose(_r2(y, yhat), float(row["r2_full"]), rtol=0.0, atol=1e-10):
                        raise BetaInterpretationContractError(f"recovered R2 mismatch for {route}/{strain} {row['selection']}")
                    for block in _block_metrics(y, yhat):
                        block_rows.append({"route": route, "strain": strain, **block, "selection": row["selection"]})

    _csv(root / "selection_summary.csv", selections, SELECTION_FIELDS)
    _csv(root / "block_metrics.csv", block_rows, BLOCK_FIELDS)
    _json(root / "manifest.json", _v3_manifest(handoff=handoff, shap_root=shap_root, prepared=prepared,
                                                 niterations=niterations, populations=populations,
                                                 maxsize=maxsize, seed=seed, recovered=True))
    for temp in root.glob("tmp*"):
        if temp.is_file():
            temp.unlink()
    _json(root / "SUCCESS.json", {
        "schema": "hong_kong_beta_pysr_success/v3_mechanism_rich", "status": "success",
        "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": _inventory(root),
    })
    return root
