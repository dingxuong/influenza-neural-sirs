"""Fail-closed low-incidence stratification and evaluation contracts.

The module implements the prespecified peak-fraction strata used by the
synthetic and Hong Kong real-data analyses.  Real-data thresholds are fitted
from eligible training-prefix outcomes only and are then applied unchanged to
validation or later external evaluation.  The module never loads the external
2023--2025 lockbox when auditing the development rolling-origin artifact.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from SIRS_PINN_v2.data.daily_multiscale_rolling_origin import (
    FOLD_ARRAY_FILENAME,
    ROOT_MANIFEST_FILENAME,
    verify_daily_multiscale_rolling_origin_artifacts,
)

SCHEMA_VERSION = 1
PRIMARY_TARGET_ARRAY = "incidence_proportion_raw"
DEFAULT_STRAIN_NAMES = ("H1", "H3", "B")
STRATUM_ORDER = ("Z", "L", "M", "H")
STRATUM_LABELS = {
    "Z": "near_zero",
    "L": "low",
    "M": "transition",
    "H": "active_high",
}
PEAK_FRACTIONS = {"z_upper": 0.01, "l_upper": 0.05, "m_upper": 0.20}
JSON_FILENAME = "low_incidence_strata_v1.json"
CSV_FILENAME = "low_incidence_strata_v1.csv"
MANIFEST_FILENAME = "sha256_manifest_v1.json"
SUCCESS_FILENAME = "SUCCESS.json"


class LowIncidenceAuditError(ValueError):
    """The low-incidence evaluation contract failed closed."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(value: Any) -> str:
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_nonnegative_vector(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise LowIncidenceAuditError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise LowIncidenceAuditError(f"{name} contains non-finite values")
    if np.any(array < 0.0):
        raise LowIncidenceAuditError(f"{name} contains negative incidence")
    return array


def fit_training_peak(values: Any) -> float:
    """Fit the real-data reference peak from eligible training outcomes only."""
    array = _as_nonnegative_vector(values, "training_reference")
    peak = float(np.max(array))
    if not peak > 0.0:
        raise LowIncidenceAuditError("training reference peak must be positive")
    return peak


def thresholds_from_peak(peak: float) -> dict[str, float]:
    peak = float(peak)
    if not math.isfinite(peak) or peak <= 0.0:
        raise LowIncidenceAuditError("reference peak must be finite and positive")
    return {
        "peak": peak,
        "z_upper": PEAK_FRACTIONS["z_upper"] * peak,
        "l_upper": PEAK_FRACTIONS["l_upper"] * peak,
        "m_upper": PEAK_FRACTIONS["m_upper"] * peak,
    }


def assign_peak_fraction_strata(values: Any, *, reference_peak: float) -> np.ndarray:
    """Assign Z/L/M/H labels using frozen fractions of ``reference_peak``."""
    array = _as_nonnegative_vector(values, "incidence")
    threshold = thresholds_from_peak(reference_peak)
    labels = np.full(array.shape, "H", dtype="<U1")
    labels[array <= threshold["m_upper"]] = "M"
    labels[array <= threshold["l_upper"]] = "L"
    labels[array <= threshold["z_upper"]] = "Z"
    return labels


def _safe_r2(reference: np.ndarray, prediction: np.ndarray) -> tuple[float | None, str | None]:
    if reference.size < 2:
        return None, "fewer_than_two_weeks"
    ss_tot = float(np.sum((reference - float(np.mean(reference))) ** 2))
    scale = max(float(np.max(reference)) ** 2 * reference.size, 1.0)
    if ss_tot <= np.finfo(np.float64).eps * scale:
        return None, "insufficient_target_variance"
    ss_res = float(np.sum((prediction - reference) ** 2))
    return 1.0 - ss_res / ss_tot, None


def stratified_incidence_metrics(
    reference: Any,
    prediction: Any,
    *,
    reference_peak: float,
) -> dict[str, Any]:
    """Compute failure-inclusive incidence metrics under frozen strata.

    R-squared is deliberately suppressed for Z/L strata.  False resurgence is
    evaluated on Z weeks; missed-wave rate is evaluated on weeks with observed
    incidence above five percent of the frozen reference peak.
    """
    truth = _as_nonnegative_vector(reference, "reference")
    pred = _as_nonnegative_vector(prediction, "prediction")
    if truth.shape != pred.shape:
        raise LowIncidenceAuditError("reference and prediction shapes differ")
    threshold = thresholds_from_peak(reference_peak)
    labels = assign_peak_fraction_strata(truth, reference_peak=reference_peak)
    absolute_error = np.abs(pred - truth)
    signed_error = pred - truth
    squared_log_error = (np.log1p(pred) - np.log1p(truth)) ** 2
    total_absolute_error = float(np.sum(absolute_error))

    rows: list[dict[str, Any]] = []
    for stratum in STRATUM_ORDER:
        mask = labels == stratum
        n = int(np.sum(mask))
        row: dict[str, Any] = {
            "stratum": stratum,
            "stratum_label": STRATUM_LABELS[stratum],
            "n_weeks": n,
            "fraction_weeks": n / truth.size,
            "r2": None,
            "r2_not_reported_reason": None,
        }
        if n == 0:
            row.update({
                "mae": None,
                "median_absolute_error": None,
                "log1p_rmse": None,
                "signed_bias": None,
                "absolute_error_contribution": 0.0,
                "target_variance": None,
                "zero_target_fraction": None,
            })
            row["r2_not_reported_reason"] = "empty_stratum"
        else:
            ref_s, pred_s = truth[mask], pred[mask]
            row.update({
                "mae": float(np.mean(absolute_error[mask])),
                "median_absolute_error": float(np.median(absolute_error[mask])),
                "log1p_rmse": float(np.sqrt(np.mean(squared_log_error[mask]))),
                "signed_bias": float(np.mean(signed_error[mask])),
                "absolute_error_contribution": (
                    float(np.sum(absolute_error[mask])) / total_absolute_error
                    if total_absolute_error > 0.0 else 0.0
                ),
                "target_variance": float(np.var(ref_s)),
                "zero_target_fraction": float(np.mean(ref_s == 0.0)),
            })
            if stratum in {"Z", "L"}:
                row["r2_not_reported_reason"] = "r2_forbidden_for_near_zero_or_low_stratum"
            else:
                r2, reason = _safe_r2(ref_s, pred_s)
                row["r2"] = r2
                row["r2_not_reported_reason"] = reason
        rows.append(row)

    z_mask = labels == "Z"
    active_mask = truth > threshold["l_upper"]
    false_resurgence = (
        float(np.mean(pred[z_mask] > threshold["l_upper"])) if np.any(z_mask) else None
    )
    missed_wave = (
        float(np.mean(pred[active_mask] < threshold["z_upper"]))
        if np.any(active_mask) else None
    )
    overall_r2, overall_r2_reason = _safe_r2(truth, pred)
    return {
        "schema_version": SCHEMA_VERSION,
        "thresholds": threshold,
        "n_weeks": int(truth.size),
        "overall": {
            "mae": float(np.mean(absolute_error)),
            "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
            "log1p_rmse": float(np.sqrt(np.mean(squared_log_error))),
            "signed_bias": float(np.mean(signed_error)),
            "r2": overall_r2,
            "r2_not_reported_reason": overall_r2_reason,
        },
        "event_metrics": {
            "false_resurgence_rate_on_Z": false_resurgence,
            "false_resurgence_denominator_weeks": int(np.sum(z_mask)),
            "missed_wave_rate_truth_above_0.05P": missed_wave,
            "missed_wave_denominator_weeks": int(np.sum(active_mask)),
        },
        "strata": rows,
    }


def summarize_observed_strata(values: Any, *, reference_peak: float) -> list[dict[str, Any]]:
    """Describe observed-incidence strata without requiring model predictions."""
    array = _as_nonnegative_vector(values, "observed_incidence")
    labels = assign_peak_fraction_strata(array, reference_peak=reference_peak)
    rows: list[dict[str, Any]] = []
    for stratum in STRATUM_ORDER:
        selected = array[labels == stratum]
        rows.append({
            "stratum": stratum,
            "stratum_label": STRATUM_LABELS[stratum],
            "n_weeks": int(selected.size),
            "fraction_weeks": float(selected.size / array.size),
            "n_exact_zero_weeks": int(np.sum(selected == 0.0)),
            "minimum": float(np.min(selected)) if selected.size else None,
            "median": float(np.median(selected)) if selected.size else None,
            "mean": float(np.mean(selected)) if selected.size else None,
            "maximum": float(np.max(selected)) if selected.size else None,
            "variance": float(np.var(selected)) if selected.size else None,
            "r2_permitted": stratum in {"M", "H"} and selected.size >= 2,
        })
    return rows


def build_development_rolling_origin_audit(
    artifact_dir: str | Path,
    *,
    strain_names: Sequence[str] = DEFAULT_STRAIN_NAMES,
) -> dict[str, Any]:
    """Audit all development folds without opening an external lockbox."""
    root = Path(artifact_dir).resolve(strict=True)
    verified = verify_daily_multiscale_rolling_origin_artifacts(root)
    root_manifest = json.loads((root / ROOT_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    if root_manifest.get("external_2023_2025_lockbox_used") is not False:
        raise LowIncidenceAuditError("development artifact reports external lockbox use")
    if root_manifest.get("excluded_2020_2022_used") is not False:
        raise LowIncidenceAuditError("development artifact includes excluded 2020--2022 rows")

    fold_order = tuple(root_manifest.get("fold_order", ()))
    if not fold_order:
        raise LowIncidenceAuditError("rolling-origin artifact has no folds")
    strain_names = tuple(str(x) for x in strain_names)
    records: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    for fold_id in fold_order:
        with np.load(root / fold_id / FOLD_ARRAY_FILENAME, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        target = np.asarray(arrays[PRIMARY_TARGET_ARRAY], dtype=np.float64)
        eligible = np.asarray(arrays["model_eligible"], dtype=bool)
        if target.ndim != 2 or target.shape[1] != len(strain_names):
            raise LowIncidenceAuditError(f"{fold_id} target/strain shape mismatch")
        train_idx = np.asarray(arrays["train_row_indices"], dtype=np.int64)
        validation_idx = np.asarray(arrays["validation_row_indices"], dtype=np.int64)
        train_idx = train_idx[eligible[train_idx]]
        validation_idx = validation_idx[eligible[validation_idx]]
        if train_idx.size == 0 or validation_idx.size == 0:
            raise LowIncidenceAuditError(f"{fold_id} has empty eligible split")

        strain_summary: list[dict[str, Any]] = []
        for column, strain in enumerate(strain_names):
            peak = fit_training_peak(target[train_idx, column])
            threshold = thresholds_from_peak(peak)
            strain_item = {"strain": strain, "training_thresholds": threshold}
            for split, indices in (("train", train_idx), ("validation", validation_idx)):
                split_rows = summarize_observed_strata(
                    target[indices, column], reference_peak=peak
                )
                for row in split_rows:
                    records.append({
                        "fold_id": fold_id,
                        "split": split,
                        "strain": strain,
                        **threshold,
                        **row,
                    })
                strain_item[f"{split}_n_weeks"] = int(indices.size)
            strain_summary.append(strain_item)
        fold_summaries.append({
            "fold_id": fold_id,
            "eligible_training_weeks": int(train_idx.size),
            "eligible_validation_weeks": int(validation_idx.size),
            "strains": strain_summary,
        })

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "audit_role": "development_only_observed_incidence_strata",
        "threshold_policy": {
            "fit_scope": "each_fold_eligible_training_prefix_only",
            "application": "apply_unchanged_to_that_fold_validation",
            "fractions_of_training_peak": PEAK_FRACTIONS,
            "labels": STRATUM_LABELS,
            "r2_policy": "forbidden_for_Z_and_L; require_nonconstant_target_elsewhere",
            "mape_policy": "forbidden_for_near_zero_strata",
        },
        "dataset_identity_sha256": root_manifest["dataset_identity_sha256"],
        "rolling_origin_manifest_sha256": root_manifest["dataset_manifest_sha256"],
        "verified_artifact": verified,
        "external_2023_2025_lockbox_used": False,
        "excluded_2020_2022_used": False,
        "formal_real_data_performance_claim_authorized": False,
        "fold_order": list(fold_order),
        "folds": fold_summaries,
        "records": records,
    }
    document["document_sha256"] = _digest(document)
    return document


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_development_rolling_origin_audit(
    document: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Atomically publish JSON/CSV/hash/SUCCESS artifacts without overwrite."""
    if document.get("external_2023_2025_lockbox_used") is not False:
        raise LowIncidenceAuditError("development audit cannot declare external lockbox use")
    if document.get("formal_real_data_performance_claim_authorized") is not False:
        raise LowIncidenceAuditError("descriptive audit cannot authorize performance claims")
    stored_document_hash = document.get("document_sha256")
    unsigned_document = dict(document)
    unsigned_document.pop("document_sha256", None)
    if stored_document_hash != _digest(unsigned_document):
        raise LowIncidenceAuditError("input document hash mismatch")
    output = Path(output_dir).resolve(strict=False)
    if output.exists() or output.is_symlink():
        raise LowIncidenceAuditError("output already exists; overwrite forbidden")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    installed = False
    try:
        json_path = staging / JSON_FILENAME
        json_path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        records = list(document.get("records", ()))
        if not records:
            raise LowIncidenceAuditError("audit document has no records")
        csv_path = staging / CSV_FILENAME
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows({key: _csv_value(value) for key, value in row.items()} for row in records)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "files": {
                JSON_FILENAME: _file_sha256(json_path),
                CSV_FILENAME: _file_sha256(csv_path),
            },
            "document_sha256": document.get("document_sha256"),
        }
        manifest_path = staging / MANIFEST_FILENAME
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        success = {
            "status": "success",
            "audit_role": document.get("audit_role"),
            "document_sha256": document.get("document_sha256"),
            "manifest_sha256": _file_sha256(manifest_path),
            "external_2023_2025_lockbox_used": False,
            "formal_real_data_performance_claim_authorized": False,
        }
        (staging / SUCCESS_FILENAME).write_text(
            json.dumps(success, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise LowIncidenceAuditError("output appeared before atomic install")
        os.replace(staging, output)
        installed = True
        verify_development_rolling_origin_audit(output)
    finally:
        if not installed and staging.exists():
            for child in staging.iterdir():
                child.unlink()
            staging.rmdir()
    return {"output_dir": output, **{p.name: p for p in output.iterdir()}}


def verify_development_rolling_origin_audit(output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir).resolve(strict=True)
    expected = {JSON_FILENAME, CSV_FILENAME, MANIFEST_FILENAME, SUCCESS_FILENAME}
    actual = {p.name for p in output.iterdir() if p.is_file()}
    if actual != expected:
        raise LowIncidenceAuditError("low-incidence artifact inventory mismatch")
    manifest = json.loads((output / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    for filename, expected_hash in manifest.get("files", {}).items():
        if filename not in {JSON_FILENAME, CSV_FILENAME}:
            raise LowIncidenceAuditError("unexpected file in hash manifest")
        if _file_sha256(output / filename) != expected_hash:
            raise LowIncidenceAuditError(f"file hash mismatch: {filename}")
    document = json.loads((output / JSON_FILENAME).read_text(encoding="utf-8"))
    stored = document.get("document_sha256")
    unsigned = dict(document)
    unsigned.pop("document_sha256", None)
    if stored != _digest(unsigned) or manifest.get("document_sha256") != stored:
        raise LowIncidenceAuditError("document hash mismatch")
    if document.get("external_2023_2025_lockbox_used") is not False:
        raise LowIncidenceAuditError("external lockbox leakage declaration")
    if document.get("formal_real_data_performance_claim_authorized") is not False:
        raise LowIncidenceAuditError("descriptive audit cannot authorize performance claims")
    success = json.loads((output / SUCCESS_FILENAME).read_text(encoding="utf-8"))
    if success.get("status") != "success" or success.get("document_sha256") != stored:
        raise LowIncidenceAuditError("success marker mismatch")
    if success.get("manifest_sha256") != _file_sha256(output / MANIFEST_FILENAME):
        raise LowIncidenceAuditError("success marker manifest hash mismatch")
    return {
        "status": "verified_development_low_incidence_audit",
        "document_sha256": stored,
        "n_records": len(document.get("records", ())),
        "fold_order": document.get("fold_order"),
        "external_2023_2025_lockbox_used": False,
    }


__all__ = [
    "CSV_FILENAME", "DEFAULT_STRAIN_NAMES", "JSON_FILENAME",
    "LowIncidenceAuditError", "MANIFEST_FILENAME", "PEAK_FRACTIONS",
    "SCHEMA_VERSION", "STRATUM_LABELS", "STRATUM_ORDER", "SUCCESS_FILENAME",
    "assign_peak_fraction_strata", "build_development_rolling_origin_audit",
    "fit_training_peak", "stratified_incidence_metrics",
    "summarize_observed_strata", "thresholds_from_peak",
    "verify_development_rolling_origin_audit",
    "write_development_rolling_origin_audit",
]
