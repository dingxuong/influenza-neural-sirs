"""Fold-local rolling-origin preprocessing for Hong Kong daily-multiscale v3.

The canonical v3 producer is unchanged.  This module reuses its raw parsers and
feature builder, but rebuilds each development fold independently.  Every
climatology/scaler is fitted on that fold's training prefix only; validation is
transform-only; 2020--2022 and the 2023--2025 lockbox are absent.  Persisted
outcomes contain only unsmoothed weekly incidence proportions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
import pandas as pd

from SIRS_PINN_v2.data import daily_multiscale_v3 as v3
from SIRS_PINN_v2.training.real_data_rolling_origin import (
    DEVELOPMENT_SEGMENT_ID, DEVELOPMENT_TRAJECTORY_ID, EXCLUDED_SEGMENT_ID,
    EXTERNAL_LOCKBOX_SEGMENT_ID, PREDECLARED_FOLDS, PRIMARY_TARGET_ARRAY,
    PRIMARY_TARGET_ROLE, build_rolling_origin_manifest,
    validate_rolling_origin_manifest,
)

PIPELINE_VERSION = "daily_multiscale_rolling_origin_v1"
SCHEMA_VERSION = 1
FOLD_ARTIFACT_SCHEMA_VERSION = 1
DEFAULT_REPRESENTATION = "daily_raw"
DEFAULT_OPTIMIZATION_SEEDS = (0, 1, 2)
ROOT_MANIFEST_FILENAME = "rolling_origin_dataset_manifest_v1.json"
SHA256_MANIFEST_FILENAME = "rolling_origin_sha256_manifest_v1.json"
FOLD_ARRAY_FILENAME = "fold_arrays_v1.npz"
FOLD_MANIFEST_FILENAME = "fold_manifest_v1.json"
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_INPUT_ARRAYS = (
    "outcome_end", "window_start", "window_end", "model_variable_names",
    "model_feature_names", "lag_week_numbers_chronological",
    "daily_window_values", "daily_window_values_z", "daily_window_observed",
    "daily_window_imputed", "daily_window_source_available",
    "lag_week_summary_features", "lag_week_summary_features_z",
    "window_summary_features", "window_summary_features_z", "model_eligible",
)


class DailyMultiscaleRollingOriginError(ValueError):
    """A fold-local preprocessing or artifact contract failed closed."""


@dataclass(frozen=True)
class FoldLocalResult:
    """One in-memory fold before persistence."""
    fold_id: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RollingOriginResult:
    """All four folds plus their immutable source/code/contract identity."""
    folds: tuple[FoldLocalResult, ...]
    dataset_identity_sha256: str
    source_files: tuple[dict[str, Any], ...]
    code_files: tuple[dict[str, Any], ...]
    rolling_origin_manifest: dict[str, Any]


def _safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        x = pd.Timestamp(value)
        if x.tzinfo is not None:
            return x.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        return x.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise DailyMultiscaleRollingOriginError("non-finite JSON number")
    return value


def _canonical(value: Any) -> str:
    try:
        return json.dumps(_safe(value), ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise DailyMultiscaleRollingOriginError(f"not strict JSON: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(_safe(value), ensure_ascii=False, allow_nan=False,
                               sort_keys=True, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"),
                           parse_constant=lambda x: (_ for _ in ()).throw(
                               ValueError(f"non-finite constant {x}")))
    except Exception as exc:
        raise DailyMultiscaleRollingOriginError(f"invalid JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DailyMultiscaleRollingOriginError(f"{path} is not a JSON object")
    return value


def _sources(items: Sequence[Mapping[str, Any]] | None) -> tuple[dict[str, Any], ...]:
    result = []
    for i, raw in enumerate(items or ()):
        item = _safe(dict(raw))
        if not isinstance(item.get("source_id"), str) or not item["source_id"]:
            raise DailyMultiscaleRollingOriginError(f"source {i} has no source_id")
        if not isinstance(item.get("source_sha256"), str) or not _HASH_RE.fullmatch(
            item["source_sha256"]
        ):
            raise DailyMultiscaleRollingOriginError(f"source {i} has invalid SHA256")
        result.append(item)
    return tuple(sorted(result, key=lambda x: (x["source_id"], str(x.get("variable", "")))))


def _code_files() -> tuple[dict[str, Any], ...]:
    paths = (Path(__file__).resolve(), Path(v3.__file__).resolve(),
             Path(__file__).resolve().parents[1] / "training" / "real_data_rolling_origin.py")
    return tuple({"path": str(p), "sha256": _file_sha(p), "size_bytes": p.stat().st_size}
                 for p in paths)


def _array_sha(array: np.ndarray) -> str:
    x = np.ascontiguousarray(np.asarray(array))
    h = hashlib.sha256()
    h.update(x.dtype.str.encode("ascii"))
    h.update(json.dumps(list(x.shape), separators=(",", ":")).encode("ascii"))
    h.update(x.tobytes())
    return h.hexdigest()


def _inventory(arrays: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {name: {"dtype": np.asarray(x).dtype.str, "shape": list(np.asarray(x).shape),
                   "sha256": _array_sha(np.asarray(x))}
            for name, x in sorted(arrays.items())}


def _fold_outcomes(outcomes: pd.DataFrame, train_end: int, val_year: int,
                   fold_id: str) -> pd.DataFrame:
    dates = pd.to_datetime(outcomes[v3.OUTCOME_COLUMN], errors="coerce")
    if dates.isna().any():
        raise DailyMultiscaleRollingOriginError("invalid outcome_end")
    frame = outcomes.loc[dates.dt.year.between(2014, val_year)].copy()
    frame[v3.OUTCOME_COLUMN] = pd.to_datetime(frame[v3.OUTCOME_COLUMN]).dt.normalize()
    frame["period_start"] = pd.to_datetime(frame["period_start"]).dt.normalize()
    years = frame[v3.OUTCOME_COLUMN].dt.year
    if set(years.unique()) != set(range(2014, val_year + 1)):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} has incomplete years")
    train = years <= train_end
    val = years == val_year
    if not train.any() or not val.any() or (~(train | val)).any():
        raise DailyMultiscaleRollingOriginError(f"{fold_id} has invalid split")
    # Temporary distinct v3 identities make its unchanged scaler train-only.
    frame.loc[train, ["segment_id", "segment_role", "trajectory_id"]] = (
        f"{fold_id}_train", "train", f"{fold_id}_fit_train")
    frame.loc[val, ["segment_id", "segment_role", "trajectory_id"]] = (
        f"{fold_id}_validation", "validation", f"{fold_id}_transform_validation")
    frame["policy_excluded"] = False
    frame["exclusion_reason"] = ""
    return frame.sort_values(v3.OUTCOME_COLUMN).reset_index(drop=True)


def _build_fold(outcomes: pd.DataFrame, blocks: Sequence[v3.SourceBlock], *,
                source_metadata: Sequence[Mapping[str, Any]], fold_id: str,
                train_end: int, val_year: int, max_gap_days: int) -> FoldLocalResult:
    built = v3.build_daily_multiscale(
        _fold_outcomes(outcomes, train_end, val_year, fold_id), blocks,
        source_metadata=source_metadata, max_gap_days=max_gap_days)
    dates = pd.to_datetime(built.weekly[v3.OUTCOME_COLUMN]).dt.normalize()
    train_mask = dates.dt.year <= train_end
    val_mask = dates.dt.year == val_year
    train_idx = np.flatnonzero(train_mask.to_numpy()).astype(np.int64)
    val_idx = np.flatnonzero(val_mask.to_numpy()).astype(np.int64)
    if not len(train_idx) or not len(val_idx) or train_idx[-1] >= val_idx[0]:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} row split is invalid")

    # Validation windows may legitimately look backward into training weather.
    # v3's independent-segment guard is inappropriate only for this eligibility
    # flag; values and all fitted parameters remain untouched and train-only.
    eligible = (built.weekly["source_coverage_complete"].to_numpy(dtype=bool)
                & built.weekly["window_all_finite"].to_numpy(dtype=bool))
    arrays = {name: (eligible if name == "model_eligible" else
                     np.asarray(built.arrays[name])) for name in _INPUT_ARRAYS}
    arrays[PRIMARY_TARGET_ARRAY] = np.asarray(built.arrays[PRIMARY_TARGET_ARRAY],
                                              dtype=np.float64)
    arrays["formal_target_role"] = np.asarray(PRIMARY_TARGET_ROLE)
    arrays["row_split"] = np.where(train_mask.to_numpy(), "train", "validation").astype("U10")
    arrays["trajectory_id"] = np.full(len(dates), DEVELOPMENT_TRAJECTORY_ID, dtype="U40")
    arrays["train_row_indices"] = train_idx
    arrays["validation_row_indices"] = val_idx
    target_arrays = [x for x in arrays if "incidence" in x.lower()]
    forbidden = [x for x in arrays if any(t in x.lower() for t in ("smooth", "sigma", "gaussian"))]
    if target_arrays != [PRIMARY_TARGET_ARRAY] or forbidden:
        raise DailyMultiscaleRollingOriginError(
            f"{fold_id} is not raw-only: targets={target_arrays}, forbidden={forbidden}")

    scalers = _safe(built.parameters["scalers"])
    climatology = _safe(built.parameters["climatology"])
    expected_scalers = {"daily_variables", "lag_week_summary_features",
                        "whole_window_summary_features"}
    if set(scalers) != expected_scalers:
        raise DailyMultiscaleRollingOriginError("unexpected v3 scaler inventory")
    declared_end = f"{train_end:04d}-12-31"
    if any(pd.Timestamp(x["fit_end"]) > pd.Timestamp(declared_end) for x in climatology):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} climatology leakage")
    if pd.Timestamp(scalers["daily_variables"]["fit_last_date"]) > pd.Timestamp(declared_end):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} scaler leakage")

    metadata = {
        "fold_artifact_schema_version": FOLD_ARTIFACT_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "upstream_pipeline_version": v3.PIPELINE_VERSION,
        "fold_id": fold_id,
        "fold_contract": {
            "training_period": {"start": "2014-01-01", "end_inclusive": declared_end,
                                "expanding": True},
            "validation_period": {"start": f"{val_year:04d}-01-01",
                                  "end_inclusive": f"{val_year:04d}-12-31",
                                  "calendar_year": val_year},
            "development_segment_id": DEVELOPMENT_SEGMENT_ID,
            "development_trajectory_id": DEVELOPMENT_TRAJECTORY_ID,
            "continuous_trajectory_no_validation_state_reset": True,
        },
        "actual_rows": {
            "total": len(dates), "training_count": len(train_idx),
            "validation_count": len(val_idx),
            "training_first_outcome_end": dates.iloc[train_idx[0]],
            "training_last_outcome_end": dates.iloc[train_idx[-1]],
            "validation_first_outcome_end": dates.iloc[val_idx[0]],
            "validation_last_outcome_end": dates.iloc[val_idx[-1]],
            "train_row_indices": train_idx.tolist(),
            "validation_row_indices": val_idx.tolist(),
        },
        "preprocessing": {
            "scaler_fit_scope": "this_fold_training_rows_only",
            "climatology_fit_scope": "this_fold_training_rows_only",
            "fit_end_inclusive": declared_end,
            "validation_behavior": "transform_only_no_refit",
            "fold_local_artifacts_required": True,
            "climatology": climatology, "scalers": scalers,
        },
        "target_policy": {
            "array": PRIMARY_TARGET_ARRAY, "role": PRIMARY_TARGET_ROLE,
            "granularity": "epidemiological_week", "transform": "none",
            "smoothed_target_allowed": False,
            "persisted_outcome_arrays": [PRIMARY_TARGET_ARRAY],
        },
        "exclusion_policy": {
            "covid_period": {"segment_id": EXCLUDED_SEGMENT_ID,
                             "start": "2020-01-01", "end_inclusive": "2022-12-31",
                             "rows_persisted": 0, "used_for_preprocessing": False},
            "external_lockbox": {"segment_id": EXTERNAL_LOCKBOX_SEGMENT_ID,
                                 "start": "2023-01-01", "end_inclusive": "2025-12-31",
                                 "rows_persisted": 0, "used_for_preprocessing": False},
        },
        "array_inventory": _inventory(arrays),
    }
    metadata["fold_content_sha256"] = _digest(metadata)
    return FoldLocalResult(fold_id, arrays, metadata)


def _identity_payload(source_files: Sequence[Mapping[str, Any]],
                      code_files: Sequence[Mapping[str, Any]],
                      fold_hashes: Mapping[str, str]) -> dict[str, Any]:
    return {
        "pipeline_version": PIPELINE_VERSION, "schema_version": SCHEMA_VERSION,
        "upstream_pipeline_version": v3.PIPELINE_VERSION,
        "source_files": source_files, "code_files": code_files,
        "fold_content_sha256": dict(fold_hashes),
        "target_policy": {"array": PRIMARY_TARGET_ARRAY, "role": PRIMARY_TARGET_ROLE,
                          "smoothed_target_allowed": False},
        "excluded_periods": ["2020-01-01/2022-12-31", "2023-01-01/2025-12-31"],
    }

def build_fold_local_daily_multiscale(
    outcomes: pd.DataFrame, source_blocks: Sequence[v3.SourceBlock], *,
    fold_id: str, source_metadata: Sequence[Mapping[str, Any]] | None = None,
    max_gap_days: int = v3.DEFAULT_MAX_GAP_DAYS,
) -> FoldLocalResult:
    """Build one named predeclared fold without touching the external lockbox."""
    specs = {spec.fold_id: spec for spec in PREDECLARED_FOLDS}
    if fold_id not in specs:
        raise DailyMultiscaleRollingOriginError(f"unknown fold_id: {fold_id}")
    if max_gap_days < 0:
        raise DailyMultiscaleRollingOriginError("max_gap_days must be non-negative")
    spec = specs[fold_id]
    return _build_fold(
        v3._validate_outcomes(outcomes), source_blocks,
        source_metadata=_sources(source_metadata), fold_id=spec.fold_id,
        train_end=spec.training_end_year, val_year=spec.validation_year,
        max_gap_days=max_gap_days,
    )

def build_daily_multiscale_rolling_origin(
    outcomes: pd.DataFrame, source_blocks: Sequence[v3.SourceBlock], *,
    source_metadata: Sequence[Mapping[str, Any]] | None = None,
    max_gap_days: int = v3.DEFAULT_MAX_GAP_DAYS,
    representation: str = DEFAULT_REPRESENTATION,
    optimization_seeds: Sequence[int] = DEFAULT_OPTIMIZATION_SEEDS,
) -> RollingOriginResult:
    """Build the exact four fold-local datasets in memory."""
    if max_gap_days < 0:
        raise DailyMultiscaleRollingOriginError("max_gap_days must be non-negative")
    checked = v3._validate_outcomes(outcomes)
    sources = _sources(source_metadata)
    code = _code_files()
    folds = tuple(_build_fold(
        checked, source_blocks, source_metadata=sources, fold_id=spec.fold_id,
        train_end=spec.training_end_year, val_year=spec.validation_year,
        max_gap_days=max_gap_days) for spec in PREDECLARED_FOLDS)
    if tuple(x.fold_id for x in folds) != tuple(x.fold_id for x in PREDECLARED_FOLDS):
        raise DailyMultiscaleRollingOriginError("fold order mismatch")
    identity = _digest(_identity_payload(
        sources, code,
        {x.fold_id: x.metadata["fold_content_sha256"] for x in folds},
    ))
    contract = build_rolling_origin_manifest(
        dataset_identity_sha256=identity, representation=representation,
        optimization_seeds=optimization_seeds)
    validate_rolling_origin_manifest(contract)
    return RollingOriginResult(folds, identity, sources, code, contract)


def _fold_manifest(fold: FoldLocalResult, result: RollingOriginResult,
                   npz_path: Path) -> dict[str, Any]:
    unsigned = {**_safe(fold.metadata),
                "dataset_identity_sha256": result.dataset_identity_sha256,
                "rolling_origin_manifest_sha256": result.rolling_origin_manifest["manifest_sha256"],
                "source_bundle_sha256": _digest(result.source_files),
                "code_bundle_sha256": _digest(result.code_files),
                "artifact": {"filename": npz_path.name, "sha256": _file_sha(npz_path),
                             "size_bytes": npz_path.stat().st_size}}
    unsigned["rolling_origin_fold_contract"] = next(
        x for x in result.rolling_origin_manifest["folds"]
        if x["fold_id"] == fold.fold_id
    )
    return {**unsigned, "fold_manifest_sha256": _digest(unsigned)}


def _remove_staging(path: Path, parent: Path, prefix: str) -> None:
    resolved, root = path.resolve(strict=False), parent.resolve(strict=False)
    if resolved.parent != root or not resolved.name.startswith(prefix):
        raise DailyMultiscaleRollingOriginError(f"unsafe staging path {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def write_daily_multiscale_rolling_origin_artifacts(
    result: RollingOriginResult, output_dir: str | Path,
) -> dict[str, Path]:
    """Atomically persist all folds; any pre-existing output is rejected."""
    output = Path(output_dir).resolve(strict=False)
    parent = output.parent
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"overwrite forbidden: {output}")
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{output.name}.tmp-{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        contract = validate_rolling_origin_manifest(result.rolling_origin_manifest)
        if contract["dataset_binding"]["dataset_identity_sha256"] != result.dataset_identity_sha256:
            raise DailyMultiscaleRollingOriginError("contract dataset binding mismatch")
        entries = {}
        for fold in result.folds:
            folder = staging / fold.fold_id
            folder.mkdir()
            npz = folder / FOLD_ARRAY_FILENAME
            np.savez_compressed(npz, **fold.arrays)
            document = _fold_manifest(fold, result, npz)
            manifest = folder / FOLD_MANIFEST_FILENAME
            _write_json(manifest, document)
            entries[fold.fold_id] = {
                "directory": fold.fold_id,
                "arrays": {"filename": npz.name, "sha256": _file_sha(npz),
                           "size_bytes": npz.stat().st_size},
                "manifest": {"filename": manifest.name, "sha256": _file_sha(manifest),
                             "size_bytes": manifest.stat().st_size,
                             "fold_manifest_sha256": document["fold_manifest_sha256"],
                             "fold_content_sha256": document["fold_content_sha256"]},
            }
        root_unsigned = {
            "schema_version": SCHEMA_VERSION, "pipeline_version": PIPELINE_VERSION,
            "upstream_pipeline_version": v3.PIPELINE_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dataset_identity_sha256": result.dataset_identity_sha256,
            "source_bundle_sha256": _digest(result.source_files),
            "code_bundle_sha256": _digest(result.code_files),
            "source_files": result.source_files, "code_files": result.code_files,
            "target_policy": {"array": PRIMARY_TARGET_ARRAY, "role": PRIMARY_TARGET_ROLE,
                              "smoothed_target_allowed": False,
                              "persisted_outcome_arrays": [PRIMARY_TARGET_ARRAY]},
            "fold_order": [x.fold_id for x in PREDECLARED_FOLDS], "folds": entries,
            "rolling_origin_contract": contract,
            "excluded_2020_2022_used": False,
            "external_2023_2025_lockbox_used": False,
            "atomic_install": True, "silent_overwrite_allowed": False,
        }
        root = {**root_unsigned, "dataset_manifest_sha256": _digest(root_unsigned)}
        root_path = staging / ROOT_MANIFEST_FILENAME
        _write_json(root_path, root)
        files = {ROOT_MANIFEST_FILENAME: {"sha256": _file_sha(root_path),
                                         "size_bytes": root_path.stat().st_size}}
        for fold_id, entry in entries.items():
            for kind in (entry["arrays"], entry["manifest"]):
                files[f"{fold_id}/{kind['filename']}"] = {
                    "sha256": kind["sha256"], "size_bytes": kind["size_bytes"]}
        sha_path = staging / SHA256_MANIFEST_FILENAME
        _write_json(sha_path, {"algorithm": "sha256", "pipeline_version": PIPELINE_VERSION,
                               "files": files})
        verify_daily_multiscale_rolling_origin_artifacts(staging)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output appeared during build: {output}")
        os.replace(staging, output)
        verify_daily_multiscale_rolling_origin_artifacts(output)
    except Exception:
        if staging.exists():
            _remove_staging(staging, parent, f".{output.name}.tmp-")
        raise
    paths = {"output_dir": output,
             "dataset_manifest": output / ROOT_MANIFEST_FILENAME,
             "sha256_manifest": output / SHA256_MANIFEST_FILENAME}
    for spec in PREDECLARED_FOLDS:
        paths[f"{spec.fold_id}_arrays"] = output / spec.fold_id / FOLD_ARRAY_FILENAME
        paths[f"{spec.fold_id}_manifest"] = output / spec.fold_id / FOLD_MANIFEST_FILENAME
    return paths


def _validate_fold(fold_id: str, manifest: Mapping[str, Any],
                   arrays: Mapping[str, np.ndarray]) -> None:
    specs = {x.fold_id: x for x in PREDECLARED_FOLDS}
    if fold_id not in specs or manifest.get("fold_id") != fold_id:
        raise DailyMultiscaleRollingOriginError("fold id mismatch")
    spec = specs[fold_id]
    stored = manifest.get("fold_manifest_sha256")
    unsigned = dict(manifest); unsigned.pop("fold_manifest_sha256", None)
    if not isinstance(stored, str) or not _HASH_RE.fullmatch(stored) or _digest(unsigned) != stored:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} manifest hash mismatch")
    names = set(arrays)
    target_like = [x for x in names if "incidence" in x.lower()]
    forbidden = [x for x in names if any(t in x.lower() for t in ("smooth", "sigma", "gaussian"))]
    if target_like != [PRIMARY_TARGET_ARRAY] or forbidden:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} target is not raw-only")
    expected_policy = {"array": PRIMARY_TARGET_ARRAY, "role": PRIMARY_TARGET_ROLE,
                       "granularity": "epidemiological_week", "transform": "none",
                       "smoothed_target_allowed": False,
                       "persisted_outcome_arrays": [PRIMARY_TARGET_ARRAY]}
    if manifest.get("target_policy") != expected_policy:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} target policy mismatch")
    inventory = manifest.get("array_inventory")
    if not isinstance(inventory, Mapping) or set(inventory) != names:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} array inventory mismatch")
    for name, value in arrays.items():
        actual = {"dtype": np.asarray(value).dtype.str, "shape": list(np.asarray(value).shape),
                  "sha256": _array_sha(np.asarray(value))}
        if inventory[name] != actual:
            raise DailyMultiscaleRollingOriginError(f"{fold_id} array tamper: {name}")

    dates = pd.to_datetime(np.asarray(arrays["outcome_end"]).astype(str))
    train = np.asarray(arrays["train_row_indices"], dtype=np.int64)
    val = np.asarray(arrays["validation_row_indices"], dtype=np.int64)
    if (not len(train) or not len(val)
            or not np.array_equal(train, np.arange(len(train), dtype=np.int64))
            or not np.array_equal(val, np.arange(len(train), len(dates), dtype=np.int64))):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} row indices mismatch")
    if set(dates[train].year) != set(range(2014, spec.training_end_year + 1)):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} training years mismatch")
    if set(dates[val].year) != {spec.validation_year}:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} validation year mismatch")
    if any(2020 <= year <= 2025 for year in dates.year):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} excluded/lockbox rows found")
    if not np.all(np.asarray(arrays["trajectory_id"]).astype(str) == DEVELOPMENT_TRAJECTORY_ID):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} trajectory mismatch")
    prep = manifest.get("preprocessing", {})
    fit_end = f"{spec.training_end_year:04d}-12-31"
    if (prep.get("fit_end_inclusive") != fit_end
            or prep.get("scaler_fit_scope") != "this_fold_training_rows_only"
            or prep.get("climatology_fit_scope") != "this_fold_training_rows_only"
            or prep.get("validation_behavior") != "transform_only_no_refit"):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} preprocessing scope mismatch")
    bound = pd.Timestamp(fit_end)
    if any(pd.Timestamp(x["fit_end"]) > bound for x in prep.get("climatology", [])):
        raise DailyMultiscaleRollingOriginError(f"{fold_id} climatology leakage")
    daily = prep.get("scalers", {}).get("daily_variables", {})
    if pd.Timestamp(daily.get("fit_last_date")) > bound:
        raise DailyMultiscaleRollingOriginError(f"{fold_id} scaler leakage")


def verify_daily_multiscale_rolling_origin_artifacts(
    output_dir: str | Path,
) -> dict[str, Any]:
    """Fail-closed verification of file, array, fold, source and code bindings."""
    output = Path(output_dir).resolve(strict=True)
    if not output.is_dir() or output.is_symlink():
        raise DailyMultiscaleRollingOriginError("output must be a real directory")
    root_path, sha_path = output / ROOT_MANIFEST_FILENAME, output / SHA256_MANIFEST_FILENAME
    root, sha = _load_json(root_path), _load_json(sha_path)
    stored = root.get("dataset_manifest_sha256")
    unsigned = dict(root); unsigned.pop("dataset_manifest_sha256", None)
    if (root.get("schema_version") != SCHEMA_VERSION
            or root.get("pipeline_version") != PIPELINE_VERSION
            or not isinstance(stored, str) or not _HASH_RE.fullmatch(stored)
            or _digest(unsigned) != stored):
        raise DailyMultiscaleRollingOriginError("root manifest schema/hash mismatch")
    if (root.get("excluded_2020_2022_used") is not False
            or root.get("external_2023_2025_lockbox_used") is not False
            or root.get("silent_overwrite_allowed") is not False):
        raise DailyMultiscaleRollingOriginError("root leakage/overwrite policy mismatch")
    if root.get("target_policy", {}).get("persisted_outcome_arrays") != [PRIMARY_TARGET_ARRAY]:
        raise DailyMultiscaleRollingOriginError("root target policy is not raw-only")
    contract = validate_rolling_origin_manifest(root["rolling_origin_contract"])
    if contract["dataset_binding"]["dataset_identity_sha256"] != root["dataset_identity_sha256"]:
        raise DailyMultiscaleRollingOriginError("dataset identity binding mismatch")
    if root.get("source_bundle_sha256") != _digest(root.get("source_files", [])):
        raise DailyMultiscaleRollingOriginError("source bundle hash mismatch")
    if root.get("code_bundle_sha256") != _digest(root.get("code_files", [])):
        raise DailyMultiscaleRollingOriginError("code bundle hash mismatch")

    expected = {ROOT_MANIFEST_FILENAME}
    for spec in PREDECLARED_FOLDS:
        expected |= {f"{spec.fold_id}/{FOLD_ARRAY_FILENAME}",
                     f"{spec.fold_id}/{FOLD_MANIFEST_FILENAME}"}
    files = sha.get("files")
    if sha.get("algorithm") != "sha256" or not isinstance(files, Mapping) or set(files) != expected:
        raise DailyMultiscaleRollingOriginError("SHA256 inventory mismatch")
    for relative, entry in files.items():
        path = output / relative
        actual = {"sha256": _file_sha(path), "size_bytes": path.stat().st_size}
        if not path.is_file() or path.is_symlink() or entry != actual:
            raise DailyMultiscaleRollingOriginError(f"file hash mismatch: {relative}")

    order = [x.fold_id for x in PREDECLARED_FOLDS]
    if root.get("fold_order") != order or set(root.get("folds", {})) != set(order):
        raise DailyMultiscaleRollingOriginError("fold set/order mismatch")
    for fold_id in order:
        entry = root["folds"][fold_id]
        npz = output / fold_id / FOLD_ARRAY_FILENAME
        manifest_path = output / fold_id / FOLD_MANIFEST_FILENAME
        if entry["arrays"]["sha256"] != _file_sha(npz):
            raise DailyMultiscaleRollingOriginError(f"{fold_id} root NPZ hash mismatch")
        if entry["manifest"]["sha256"] != _file_sha(manifest_path):
            raise DailyMultiscaleRollingOriginError(f"{fold_id} root JSON hash mismatch")
        manifest = _load_json(manifest_path)
        if (manifest.get("dataset_identity_sha256") != root["dataset_identity_sha256"]
                or manifest.get("rolling_origin_manifest_sha256") != contract["manifest_sha256"]
                or manifest.get("source_bundle_sha256") != root["source_bundle_sha256"]
                or manifest.get("code_bundle_sha256") != root["code_bundle_sha256"]):
            raise DailyMultiscaleRollingOriginError(f"{fold_id} provenance binding mismatch")
        try:
            with np.load(npz, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
        except Exception as exc:
            raise DailyMultiscaleRollingOriginError(f"cannot load {fold_id}: {exc}") from exc
        _validate_fold(fold_id, manifest, arrays)
    return root


def preprocess_hong_kong_daily_multiscale_rolling_origin(
    raw_root: str | Path, output_dir: str | Path, *,
    max_gap_days: int = v3.DEFAULT_MAX_GAP_DAYS,
    representation: str = DEFAULT_REPRESENTATION,
    optimization_seeds: Sequence[int] = DEFAULT_OPTIMIZATION_SEEDS,
) -> dict[str, Path]:
    """Build and persist all four folds directly from ``Raw_Data_Export``."""
    raw_root = Path(raw_root)
    outcomes = v3.load_hong_kong_outcomes(raw_root)
    blocks, environment = v3.load_hong_kong_source_blocks(raw_root)
    metadata = (v3._influenza_source_metadata(raw_root, outcomes), *environment)
    result = build_daily_multiscale_rolling_origin(
        outcomes, blocks, source_metadata=metadata, max_gap_days=max_gap_days,
        representation=representation, optimization_seeds=optimization_seeds)
    return write_daily_multiscale_rolling_origin_artifacts(result, output_dir)


__all__ = [
    "DEFAULT_OPTIMIZATION_SEEDS", "DEFAULT_REPRESENTATION",
    "DailyMultiscaleRollingOriginError", "FOLD_ARRAY_FILENAME",
    "FOLD_ARTIFACT_SCHEMA_VERSION", "FOLD_MANIFEST_FILENAME",
    "FoldLocalResult", "PIPELINE_VERSION", "ROOT_MANIFEST_FILENAME",
    "RollingOriginResult", "SCHEMA_VERSION", "SHA256_MANIFEST_FILENAME",
    "build_daily_multiscale_rolling_origin", "build_fold_local_daily_multiscale",
    "preprocess_hong_kong_daily_multiscale_rolling_origin",
    "verify_daily_multiscale_rolling_origin_artifacts",
    "write_daily_multiscale_rolling_origin_artifacts",
]




