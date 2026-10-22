"""Fail-closed diagnostics for completed Hong Kong Hard-RK4 reconstructions.

The module consumes a *completed* versioned multiple-shooting reconstruction
without mutating it.  It verifies the source artifact inventory first, then
writes a separate, versioned diagnostic handoff containing:

* segment-objective and global single-shooting descriptive metrics;
* prespecified peak-fraction low-incidence strata;
* physical beta range/variation diagnostics;
* lag-attention simplex, entropy and dominant-lag summaries.

It intentionally does not turn the reconstruction into a forecast claim and
does not estimate causal effects.  The resulting artifacts are the auditable
bridge to the later beta/SHAP/PySR stage.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

from SIRS_PINN_v2.analysis.low_incidence_stratification_v1 import (
    stratified_incidence_metrics,
)

SCHEMA = "hong_kong_hard_rk4_reconstruction_diagnostics/v1"
SUCCESS_FILENAME = "SUCCESS.json"
REQUIRED_SOURCE_ARTIFACTS = (
    "config.json",
    "trajectory.csv",
    "beta_attention.npz",
    "reconstruction_metrics.json",
    "single_shooting_diagnostic.json",
    "single_shooting_diagnostic.npz",
    "interpretation_handoff.json",
)
STRAINS = ("H1", "H3", "B")


class ReconstructionDiagnosticsError(ValueError):
    """Raised when the completed-reconstruction diagnostic contract fails."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    serialized = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(serialized)
        temporary = Path(handle.name)
    temporary.replace(path)


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    temporary.replace(path)


def _load_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReconstructionDiagnosticsError(f"cannot load {name}: {error}") from error
    if not isinstance(value, dict):
        raise ReconstructionDiagnosticsError(f"{name} must be a JSON object")
    return value


def _finite_nonnegative(values: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ReconstructionDiagnosticsError(f"{name} must have ndim={ndim}, got {array.ndim}")
    if array.size == 0 or not np.isfinite(array).all():
        raise ReconstructionDiagnosticsError(f"{name} must be nonempty and finite")
    if np.any(array < 0.0):
        raise ReconstructionDiagnosticsError(f"{name} contains a negative value")
    return array


def _r2(observed: np.ndarray, fitted: np.ndarray) -> float | None:
    if observed.size < 2:
        return None
    centered = observed - np.mean(observed)
    total = float(np.dot(centered, centered))
    scale = max(float(np.max(observed)) ** 2 * observed.size, 1.0)
    if total <= np.finfo(np.float64).eps * scale:
        return None
    return float(1.0 - np.sum((fitted - observed) ** 2) / total)


def _fit_metrics(observed: np.ndarray, fitted: np.ndarray) -> dict[str, float | None]:
    return {
        "n_weeks": int(observed.size),
        "mae": float(np.mean(np.abs(fitted - observed))),
        "rmse": float(np.sqrt(np.mean((fitted - observed) ** 2))),
        "signed_bias": float(np.mean(fitted - observed)),
        "r2": _r2(observed, fitted),
        "observed_min": float(np.min(observed)),
        "observed_max": float(np.max(observed)),
        "fitted_min": float(np.min(fitted)),
        "fitted_max": float(np.max(fitted)),
    }


def _verify_source_inventory(run_dir: Path) -> dict[str, Any]:
    marker = run_dir / "_SUCCESS.json"
    if not marker.is_file():
        raise ReconstructionDiagnosticsError("source run has no _SUCCESS.json; refusing incomplete/failed run")
    success = _load_json(marker, "source _SUCCESS.json")
    if success.get("status") != "success" or success.get("success_written_last") is not True:
        raise ReconstructionDiagnosticsError("source run success marker does not satisfy final-write contract")
    inventory = success.get("artifact_inventory")
    if not isinstance(inventory, dict) or not inventory:
        raise ReconstructionDiagnosticsError("source success marker lacks artifact inventory")
    for name in REQUIRED_SOURCE_ARTIFACTS:
        entry = inventory.get(name)
        source = run_dir / name
        if not isinstance(entry, dict) or not source.is_file():
            raise ReconstructionDiagnosticsError(f"required source artifact missing/inventory absent: {name}")
        expected_hash = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        if not isinstance(expected_hash, str) or not isinstance(expected_size, int):
            raise ReconstructionDiagnosticsError(f"invalid inventory entry: {name}")
        if source.stat().st_size != expected_size or _sha256(source) != expected_hash:
            raise ReconstructionDiagnosticsError(f"source artifact inventory verification failed: {name}")
    return success


def _validate_protocol(config: Mapping[str, Any]) -> None:
    if config.get("estimand") != "in_sample_ode_constrained_reconstruction":
        raise ReconstructionDiagnosticsError("diagnostic only accepts the locked in-sample reconstruction estimand")
    if config.get("forecast_claim_authorized") is not False:
        raise ReconstructionDiagnosticsError("source run is not explicitly forecast-disabled")
    if config.get("rho_fixed") != 1.62:
        raise ReconstructionDiagnosticsError("primary reconstruction diagnostics lock rho=1.62")
    if config.get("no_policy_gap_bridge") is not True:
        raise ReconstructionDiagnosticsError("source run does not explicitly prohibit COVID-policy-gap bridging")
    trajectory = config.get("trajectory")
    if not isinstance(trajectory, Mapping) or trajectory.get("requested") not in {"pre_2020", "post_2022"}:
        raise ReconstructionDiagnosticsError("source trajectory identity is missing/invalid")
    beta = config.get("beta_parameterization")
    if not isinstance(beta, Mapping) or beta.get("beta_output_contract") != "raw_beta_logits_softplus_v2":
        raise ReconstructionDiagnosticsError("source run does not use the audited raw-logit beta v2 contract")


def _trajectory_arrays(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        raise ReconstructionDiagnosticsError(f"cannot read trajectory.csv: {error}") from error
    if not rows:
        raise ReconstructionDiagnosticsError("trajectory.csv is empty")
    expected = {"date", "segment_id"}
    for strain in STRAINS:
        expected.update({f"observed_{strain}", f"fitted_{strain}", f"beta_{strain}"})
    missing = expected - set(rows[0])
    if missing:
        raise ReconstructionDiagnosticsError(f"trajectory.csv missing required columns: {sorted(missing)}")
    try:
        dates = [str(row["date"]) for row in rows]
        observed = np.asarray([[float(row[f"observed_{s}"]) for s in STRAINS] for row in rows], dtype=np.float64)
        fitted = np.asarray([[float(row[f"fitted_{s}"]) for s in STRAINS] for row in rows], dtype=np.float64)
        beta = np.asarray([[float(row[f"beta_{s}"]) for s in STRAINS] for row in rows], dtype=np.float64)
    except (KeyError, ValueError) as error:
        raise ReconstructionDiagnosticsError(f"trajectory.csv includes invalid numeric values: {error}") from error
    return dates, _finite_nonnegative(observed, "trajectory observed", ndim=2), _finite_nonnegative(fitted, "trajectory fitted", ndim=2), _finite_nonnegative(beta, "trajectory beta", ndim=2)


def _verify_metric_equivalence(metrics: Mapping[str, Any], observed: np.ndarray, fitted: np.ndarray) -> dict[str, dict[str, float | None]]:
    source = metrics.get("per_strain")
    if not isinstance(source, Mapping):
        raise ReconstructionDiagnosticsError("reconstruction_metrics lacks per_strain")
    derived: dict[str, dict[str, float | None]] = {}
    for index, strain in enumerate(STRAINS):
        expected = source.get(strain)
        if not isinstance(expected, Mapping):
            raise ReconstructionDiagnosticsError(f"reconstruction_metrics lacks {strain}")
        item = _fit_metrics(observed[:, index], fitted[:, index])
        for field in ("mae", "rmse", "r2"):
            actual = expected.get(field)
            calculated = item[field]
            if actual is None or calculated is None or not math.isclose(float(actual), float(calculated), rel_tol=0.0, abs_tol=2e-12):
                raise ReconstructionDiagnosticsError(f"trajectory/metric mismatch for {strain}/{field}")
        derived[strain] = item
    return derived


def _load_single_shooting(path: Path, metadata: Mapping[str, Any], n_weeks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if metadata.get("contract_checked") is not True or metadata.get("evaluation_mode") != "full_single_shooting_from_initial_state":
        raise ReconstructionDiagnosticsError("single-shooting diagnostic contract is missing")
    gate = metadata.get("physics_gate")
    if not isinstance(gate, Mapping) or gate.get("passed") is not True:
        raise ReconstructionDiagnosticsError("single-shooting physics gate did not pass")
    try:
        with np.load(path, allow_pickle=False) as archive:
            observed = np.asarray(archive["observed_incidence"], dtype=np.float64)
            fitted = np.asarray(archive["fitted_incidence"], dtype=np.float64)
            beta = np.asarray(archive["beta"], dtype=np.float64)
    except (OSError, KeyError, ValueError) as error:
        raise ReconstructionDiagnosticsError(f"cannot load valid single-shooting arrays: {error}") from error
    for name, array in (("single-shooting observed", observed), ("single-shooting fitted", fitted), ("single-shooting beta", beta)):
        _finite_nonnegative(array, name, ndim=2)
        if array.shape != (n_weeks, len(STRAINS)):
            raise ReconstructionDiagnosticsError(f"{name} shape mismatch: {array.shape}")
    return observed, fitted, beta


def _beta_attention_summary(beta: np.ndarray, attention: np.ndarray, lag_order: np.ndarray) -> list[dict[str, Any]]:
    if beta.ndim != 2 or beta.shape[1] != len(STRAINS):
        raise ReconstructionDiagnosticsError("beta has invalid shape")
    if attention.shape != (beta.shape[0], len(STRAINS), attention.shape[-1]) or attention.ndim != 3:
        raise ReconstructionDiagnosticsError("attention has invalid shape")
    if lag_order.ndim != 1 or attention.shape[-1] != lag_order.size:
        raise ReconstructionDiagnosticsError("lag order and attention length mismatch")
    if not np.isfinite(attention).all() or np.any(attention < -1e-12):
        raise ReconstructionDiagnosticsError("attention is not finite/nonnegative")
    if not np.allclose(attention.sum(axis=-1), 1.0, rtol=0.0, atol=2e-10):
        raise ReconstructionDiagnosticsError("attention does not satisfy simplex normalization")
    rows: list[dict[str, Any]] = []
    for column, strain in enumerate(STRAINS):
        b = beta[:, column]
        a = attention[:, column, :]
        entropy = -np.sum(a * np.log(np.maximum(a, np.finfo(np.float64).tiny)), axis=1)
        dominant = np.argmax(a, axis=1)
        for lag_index, lag_week in enumerate(lag_order.tolist()):
            rows.append({
                "strain": strain,
                "lag_position": int(lag_index),
                "lag_week": int(lag_week),
                "mean_attention": float(np.mean(a[:, lag_index])),
                "sd_attention": float(np.std(a[:, lag_index])),
                "dominant_lag_fraction": float(np.mean(dominant == lag_index)),
                "beta_min_per_day": float(np.min(b)),
                "beta_max_per_day": float(np.max(b)),
                "beta_mean_per_day": float(np.mean(b)),
                "beta_sd_per_day": float(np.std(b)),
                "beta_mean_abs_week_change": float(np.mean(np.abs(np.diff(b)))) if b.size > 1 else 0.0,
                "beta_max_abs_week_change": float(np.max(np.abs(np.diff(b)))) if b.size > 1 else 0.0,
                "attention_mean_entropy": float(np.mean(entropy)),
                "attention_min_entropy": float(np.min(entropy)),
            })
    return rows


def build_reconstruction_diagnostics(run_dir: str | Path) -> dict[str, Any]:
    """Validate a completed run and derive JSON/CSV-ready diagnostics."""
    root = Path(run_dir).resolve(strict=True)
    source_success = _verify_source_inventory(root)
    config = _load_json(root / "config.json", "config.json")
    _validate_protocol(config)
    metrics = _load_json(root / "reconstruction_metrics.json", "reconstruction_metrics.json")
    single_metadata = _load_json(root / "single_shooting_diagnostic.json", "single_shooting_diagnostic.json")
    handoff = _load_json(root / "interpretation_handoff.json", "interpretation_handoff.json")
    if handoff.get("causal_claim_authorized") is not False or handoff.get("forecast_claim_authorized") is not False:
        raise ReconstructionDiagnosticsError("interpretation handoff incorrectly authorizes causal/forecast claims")

    dates, observed, fitted, beta = _trajectory_arrays(root / "trajectory.csv")
    if observed.shape[1] != len(STRAINS):
        raise ReconstructionDiagnosticsError("trajectory strain dimension mismatch")
    segmented = _verify_metric_equivalence(metrics, observed, fitted)
    physics = metrics.get("reconstruction_physics_gate")
    if not isinstance(physics, Mapping) or physics.get("passed") is not True:
        raise ReconstructionDiagnosticsError("segmented reconstruction physics gate did not pass")

    single_observed, single_fitted, single_beta = _load_single_shooting(
        root / "single_shooting_diagnostic.npz", single_metadata, observed.shape[0]
    )
    if not np.allclose(single_observed, observed, rtol=0.0, atol=0.0):
        raise ReconstructionDiagnosticsError("single-shooting observed incidence differs from reconstruction target")

    with np.load(root / "beta_attention.npz", allow_pickle=False) as archive:
        beta_npz = _finite_nonnegative(archive["beta"], "beta_attention beta", ndim=2)
        attention = np.asarray(archive["attention"], dtype=np.float64)
        lag_order = np.asarray(archive["lag_week_order"], dtype=np.int64)
        archive_dates = [str(x) for x in archive["dates"].tolist()]
    if archive_dates != dates or not np.allclose(beta_npz, beta, rtol=0.0, atol=2e-12):
        raise ReconstructionDiagnosticsError("beta_attention artifact does not exactly match trajectory.csv")
    beta_lag_rows = _beta_attention_summary(beta, attention, lag_order)

    strata_rows: list[dict[str, Any]] = []
    strata_json: dict[str, Any] = {}
    global_fit: dict[str, dict[str, float | None]] = {}
    for column, strain in enumerate(STRAINS):
        peak = float(np.max(observed[:, column]))
        stratum = stratified_incidence_metrics(observed[:, column], fitted[:, column], reference_peak=peak)
        strata_json[strain] = stratum
        for row in stratum["strata"]:
            strata_rows.append({"strain": strain, "reference_peak": peak, **row})
        global_fit[strain] = _fit_metrics(single_observed[:, column], single_fitted[:, column])

    return {
        "schema": SCHEMA,
        "created_at_utc": _utc(),
        "diagnostic_role": "postfit descriptive audit and beta/attribution handoff; not a forecast or causal-effect analysis",
        "source_run": {
            "path": str(root),
            "success_marker_sha256": _sha256(root / "_SUCCESS.json"),
            "artifact_inventory": source_success["artifact_inventory"],
            "dataset_identity_sha256": config.get("dataset_identity_sha256"),
            "representation_contract_sha256": config.get("representation_contract", {}).get("contract_sha256"),
            "trajectory": config["trajectory"],
            "rho_fixed": config["rho_fixed"],
            "beta_output_contract": config["beta_parameterization"]["beta_output_contract"],
        },
        "claim_boundary": {
            "estimand": config["estimand"],
            "forecast_claim_authorized": False,
            "causal_claim_authorized": False,
            "policy_gap_bridge_prohibited": True,
            "full_single_shooting_audit_required_and_passed": True,
        },
        "physics_gate": {
            "segmented": metrics["reconstruction_physics_gate"],
            "full_single_shooting": single_metadata["physics_gate"],
        },
        "segmented_objective_fit": segmented,
        "global_single_shooting_diagnostic_fit": global_fit,
        "low_incidence_peak_strata_policy": {
            "reference": "complete in-sample observed trajectory per strain; descriptive only",
            "fractions_of_observed_peak": {"near_zero_upper": 0.01, "low_upper": 0.05, "transition_upper": 0.20},
            "r2_policy": "not reported for near-zero and low strata",
        },
        "stratified_segmented_fit": strata_json,
        "beta_attention_summary": beta_lag_rows,
        "source_metrics": {
            "best_epoch": metrics.get("best_epoch"),
            "last_epoch": metrics.get("last_epoch"),
            "best_variance_normalized_reconstruction_loss": metrics.get("best_variance_normalized_reconstruction_loss"),
            "single_shooting_reconstruction_loss": metrics.get("single_shooting_reconstruction_loss"),
            "segment_count": metrics.get("reconstruction_physics", {}).get("segment_count"),
            "n_weeks": int(observed.shape[0]),
            "date_start": dates[0],
            "date_end": dates[-1],
            "single_shooting_beta_matches_segmented_beta": bool(np.allclose(single_beta, beta, rtol=0.0, atol=2e-12)),
        },
        "csv_rows": {"stratified_segmented_fit": strata_rows, "beta_attention_summary": beta_lag_rows},
    }


def write_reconstruction_diagnostics(document: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write immutable diagnostic artifacts and final success marker."""
    root = Path(output_dir)
    if root.exists():
        raise ReconstructionDiagnosticsError(f"refusing to overwrite diagnostics directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    try:
        payload = {key: value for key, value in document.items() if key != "csv_rows"}
        _atomic_json(root / "reconstruction_diagnostics.json", payload)
        strata_rows = list(document["csv_rows"]["stratified_segmented_fit"])
        beta_rows = list(document["csv_rows"]["beta_attention_summary"])
        _atomic_csv(
            root / "stratified_segmented_fit.csv", strata_rows,
            ("strain", "reference_peak", "stratum", "stratum_label", "n_weeks", "fraction_weeks", "mae", "median_absolute_error", "log1p_rmse", "signed_bias", "absolute_error_contribution", "target_variance", "zero_target_fraction", "r2", "r2_not_reported_reason"),
        )
        _atomic_csv(
            root / "beta_attention_summary.csv", beta_rows,
            ("strain", "lag_position", "lag_week", "mean_attention", "sd_attention", "dominant_lag_fraction", "beta_min_per_day", "beta_max_per_day", "beta_mean_per_day", "beta_sd_per_day", "beta_mean_abs_week_change", "beta_max_abs_week_change", "attention_mean_entropy", "attention_min_entropy"),
        )
        inventory = {
            name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size}
            for name in ("reconstruction_diagnostics.json", "stratified_segmented_fit.csv", "beta_attention_summary.csv")
        }
        _atomic_json(root / SUCCESS_FILENAME, {
            "schema": "hong_kong_hard_rk4_reconstruction_diagnostics_success/v1",
            "status": "success",
            "success_written_last": True,
            "completed_at_utc": _utc(),
            "artifact_inventory": inventory,
        })
    except Exception:
        # Deliberately leave partial output evidence for debugging; no success marker is written.
        raise
    return root


def verify_reconstruction_diagnostics(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir).resolve(strict=True)
    success = _load_json(root / SUCCESS_FILENAME, SUCCESS_FILENAME)
    if success.get("status") != "success" or success.get("success_written_last") is not True:
        raise ReconstructionDiagnosticsError("diagnostic success marker contract failed")
    inventory = success.get("artifact_inventory")
    if not isinstance(inventory, Mapping):
        raise ReconstructionDiagnosticsError("diagnostic inventory missing")
    for name, entry in inventory.items():
        if not isinstance(entry, Mapping) or not (root / name).is_file():
            raise ReconstructionDiagnosticsError(f"diagnostic inventory item missing: {name}")
        if (root / name).stat().st_size != entry.get("size_bytes") or _sha256(root / name) != entry.get("sha256"):
            raise ReconstructionDiagnosticsError(f"diagnostic artifact digest mismatch: {name}")
    document = _load_json(root / "reconstruction_diagnostics.json", "reconstruction_diagnostics.json")
    if document.get("schema") != SCHEMA or document.get("claim_boundary", {}).get("forecast_claim_authorized") is not False:
        raise ReconstructionDiagnosticsError("diagnostic document contract mismatch")
    return {"status": "verified", "output_dir": str(root), "source_run": document["source_run"]["path"]}
