"""Fail-closed rolling-origin declarations for the Hong Kong real-data v3 path.

The module performs no training.  It freezes development folds, leakage rules,
preprocessing scope, seed nesting, and continuous single-shooting evaluation
for a later runner.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

ROLLING_ORIGIN_SCHEMA_VERSION = 1
ROLLING_ORIGIN_AUTHORIZATION_SCHEMA_VERSION = 1
FOLD_EXECUTION_SCHEMA_VERSION = 1
PIPELINE_VERSION = "daily_multiscale_v3"
DEVELOPMENT_SEGMENT_ID = "hk_2014_2019"
DEVELOPMENT_TRAJECTORY_ID = "hk_trajectory_2014_2019"
EXCLUDED_SEGMENT_ID = "hk_2020_2022"
EXTERNAL_LOCKBOX_SEGMENT_ID = "hk_2023_2025"
EXTERNAL_LOCKBOX_TRAJECTORY_ID = "hk_trajectory_2023_2025"
PRIMARY_TARGET_ARRAY = "incidence_proportion_raw"
PRIMARY_TARGET_ROLE = "formal_raw_weekly_incidence"
# All three predeclared environmental views use the same raw weekly target and
# continuous hard-RK4 evaluator.  Keeping A in this contract is required for a
# fair A/B/C rolling-origin comparison; it does not change the observation or
# physics gates.
SUPPORTED_REPRESENTATIONS = (
    "weekly_mean", "lag_week_rich_summary", "daily_raw",
)
SINGLE_SHOOTING_MODE = "continuous_single_shooting_from_training_trajectory_initial_state"
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class RealDataRollingOriginError(ValueError):
    """A split, authorization, or execution declaration failed closed."""


@dataclass(frozen=True)
class RollingOriginFold:
    fold_id: str
    training_end_year: int
    validation_year: int


PREDECLARED_FOLDS = (
    RollingOriginFold("fold_2016", 2015, 2016),
    RollingOriginFold("fold_2017", 2016, 2017),
    RollingOriginFold("fold_2018", 2017, 2018),
    RollingOriginFold("fold_2019", 2018, 2019),
)


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise RealDataRollingOriginError(f"not strict JSON: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _copy(value: Any) -> Any:
    return json.loads(_canonical(value))


def _hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise RealDataRollingOriginError(f"{label} must be a lowercase SHA256")
    return value


def _keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    if set(value) != expected:
        raise RealDataRollingOriginError(
            f"{label} schema mismatch; missing={sorted(expected-set(value))}, "
            f"extra={sorted(set(value)-expected)}"
        )


def _verified(value: Mapping[str, Any], hash_key: str, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    doc = _copy(dict(value))
    stored = _hash(doc.get(hash_key), f"{label}.{hash_key}")
    unsigned = dict(doc)
    unsigned.pop(hash_key, None)
    if _digest(unsigned) != stored:
        raise RealDataRollingOriginError(f"{label} hash mismatch")
    return doc


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RealDataRollingOriginError(f"{label} must be a non-empty string")
    return value


def _fold_payload(spec: RollingOriginFold) -> dict[str, Any]:
    train_end = f"{spec.training_end_year:04d}-12-31"
    val_start = f"{spec.validation_year:04d}-01-01"
    val_end = f"{spec.validation_year:04d}-12-31"
    return {
        "fold_id": spec.fold_id,
        "temporal_unit": "calendar_year_validation_fold",
        "development_trajectory_id": DEVELOPMENT_TRAJECTORY_ID,
        "training_period": {"start": "2014-01-01", "end_inclusive": train_end,
                            "expanding": True},
        "validation_period": {"start": val_start, "end_inclusive": val_end,
                              "calendar_year": spec.validation_year},
        "preprocessing": {
            "scaler_fit_scope": "this_fold_training_rows_only",
            "climatology_fit_scope": "this_fold_training_rows_only",
            "fit_end_inclusive": train_end,
            "validation_behavior": "transform_only_no_refit",
            "fold_local_artifacts_required": True,
        },
        "state_initialization": {
            "source": "training_trajectory_initial_state_parameter_only",
            "validation_incidence_anchor_allowed": False,
            "future_incidence_anchor_allowed": False,
            "state_reset_at_validation_boundary": False,
        },
        "evaluation": {
            "mode": SINGLE_SHOOTING_MODE,
            "integration_start": "training_trajectory_initial_state",
            "integration_end_inclusive": val_end,
            "validation_metrics_start": val_start,
            "validation_metrics_end_inclusive": val_end,
            "state_reset_at_validation_boundary": False,
            "multiple_shooting_training_auxiliary_only": True,
        },
        "selection_eligible": True,
    }


def _unsigned_manifest(dataset_hash: str, representation: str,
                       seeds: list[int], protocol_id: str) -> dict[str, Any]:
    return {
        "rolling_origin_schema_version": ROLLING_ORIGIN_SCHEMA_VERSION,
        "contract_type": "predeclared_real_data_development_rolling_origin",
        "protocol_id": protocol_id,
        "dataset_binding": {
            "pipeline_version": PIPELINE_VERSION,
            "dataset_identity_sha256": dataset_hash,
            "representation": representation,
            "development_segment_id": DEVELOPMENT_SEGMENT_ID,
            "development_trajectory_id": DEVELOPMENT_TRAJECTORY_ID,
            "development_start": "2014-01-01",
            "development_end_inclusive": "2019-12-31",
        },
        "excluded_period": {
            "segment_id": EXCLUDED_SEGMENT_ID, "start": "2020-01-01",
            "end_inclusive": "2022-12-31",
            "policy": "fully_excluded_from_training_validation_preprocessing_and_selection",
            "used": False,
        },
        "external_lockbox": {
            "segment_id": EXTERNAL_LOCKBOX_SEGMENT_ID,
            "trajectory_id": EXTERNAL_LOCKBOX_TRAJECTORY_ID,
            "start": "2023-01-01", "end_inclusive": "2025-12-31",
            "policy": "locked_post_selection_external_evaluation_only",
            "used_for_fold_selection": False, "used_for_preprocessing": False,
            "used_for_state_anchoring": False, "locked": True,
        },
        "target_policy": {
            "array": PRIMARY_TARGET_ARRAY, "role": PRIMARY_TARGET_ROLE,
            "granularity": "epidemiological_week", "transform": "none",
            "smoothed_target_allowed": False,
        },
        "preprocessing_policy": {
            "fit_unit": "temporal_fold",
            "scaler": "fold_local_training_rows_only",
            "climatology": "fold_local_training_rows_only",
            "validation": "transform_only_no_refit",
            "global_2014_2019_fit_forbidden": True,
            "excluded_period_fit_forbidden": True,
            "external_lockbox_fit_forbidden": True,
            "per_fold_hash_bound_artifacts_required": True,
        },
        "state_anchor_policy": {
            "training_initial_state_parameter_allowed": True,
            "validation_incidence_anchor_allowed": False,
            "future_or_holdout_incidence_anchor_allowed": False,
            "validation_boundary_state_reset_allowed": False,
        },
        "evaluation_policy": {
            "required_mode": SINGLE_SHOOTING_MODE,
            "integration_start": "training_trajectory_initial_state",
            "continuous_through_training_and_validation": True,
            "validation_boundary_state_reset_allowed": False,
            "multiple_shooting_training_auxiliary_only": True,
            "final_physics_gate_may_be_lowered": False,
        },
        "repetition_policy": {
            "statistical_unit": "temporal_fold",
            "optimization_seed_role": "nested_repeated_optimization_within_fold",
            "optimization_seeds": seeds,
            "aggregate_seeds_within_fold_before_cross_fold_summary": True,
            "seeds_are_independent_temporal_units": False,
        },
        "folds": [_fold_payload(spec) for spec in PREDECLARED_FOLDS],
        "authorization_policy": {
            "separate_hash_verified_document_required": True,
            "scope": "development_rolling_origin_only",
            "does_not_unlock_external_lockbox": True,
            "manifest_is_non_authorizing": True,
        },
    }


def build_rolling_origin_manifest(
    *, dataset_identity_sha256: str, representation: str,
    optimization_seeds: Sequence[int] = (0, 1, 2),
    protocol_id: str = "hk_real_data_rolling_origin_v1",
) -> dict[str, Any]:
    """Build the immutable four-fold development manifest."""
    _hash(dataset_identity_sha256, "dataset_identity_sha256")
    _nonempty(protocol_id, "protocol_id")
    if representation not in SUPPORTED_REPRESENTATIONS:
        raise RealDataRollingOriginError("unsupported representation")
    seeds = list(optimization_seeds)
    if len(seeds) < 2:
        raise RealDataRollingOriginError("at least two nested optimization seeds are required")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise RealDataRollingOriginError("optimization seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise RealDataRollingOriginError("optimization seeds must be unique")
    unsigned = _unsigned_manifest(dataset_identity_sha256, representation, seeds, protocol_id)
    result = dict(unsigned)
    result["manifest_sha256"] = _digest(unsigned)
    return validate_rolling_origin_manifest(result)


def validate_rolling_origin_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate exact schema, hash, boundaries, and leakage semantics."""
    doc = _verified(manifest, "manifest_sha256", "rolling_origin_manifest")
    top_keys = {
        "rolling_origin_schema_version", "contract_type", "protocol_id",
        "dataset_binding", "excluded_period", "external_lockbox", "target_policy",
        "preprocessing_policy", "state_anchor_policy", "evaluation_policy",
        "repetition_policy", "folds", "authorization_policy", "manifest_sha256",
    }
    _keys(doc, top_keys, "rolling_origin_manifest")
    binding = doc["dataset_binding"]
    _keys(binding, {"pipeline_version", "dataset_identity_sha256", "representation",
                    "development_segment_id", "development_trajectory_id",
                    "development_start", "development_end_inclusive"},
          "dataset_binding")
    _hash(binding["dataset_identity_sha256"], "dataset identity")
    _nonempty(doc["protocol_id"], "protocol_id")
    seeds = doc.get("repetition_policy", {}).get("optimization_seeds")
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise RealDataRollingOriginError("at least two nested optimization seeds are required")
    if any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise RealDataRollingOriginError("invalid nested optimization seeds")
    if binding["representation"] not in SUPPORTED_REPRESENTATIONS:
        raise RealDataRollingOriginError("unsupported representation")
    expected = _unsigned_manifest(
        binding["dataset_identity_sha256"], binding["representation"], seeds,
        doc["protocol_id"],
    )
    observed_unsigned = dict(doc)
    observed_unsigned.pop("manifest_sha256")
    if observed_unsigned != expected:
        raise RealDataRollingOriginError(
            "rolling-origin semantics mismatch: exact four folds, fold-local preprocessing, "
            "raw weekly target, leakage exclusions, nested seeds, and continuous "
            "single-shooting are mandatory"
        )
    return doc


def _validate_utc(value: Any) -> None:
    if not isinstance(value, str) or _UTC_RE.fullmatch(value) is None:
        raise RealDataRollingOriginError("issued_at_utc must use YYYY-MM-DDTHH:MM:SSZ")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise RealDataRollingOriginError("issued_at_utc is invalid") from exc
    if parsed.tzinfo != timezone.utc:
        raise RealDataRollingOriginError("issued_at_utc must be UTC")


def build_rolling_origin_authorization(
    manifest: Mapping[str, Any], *, authorization_id: str,
    authorized_by: str, issued_at_utc: str,
) -> dict[str, Any]:
    """Create a separate authorization bound to one manifest and dataset."""
    checked = validate_rolling_origin_manifest(manifest)
    _nonempty(authorization_id, "authorization_id")
    _nonempty(authorized_by, "authorized_by")
    _validate_utc(issued_at_utc)
    unsigned = {
        "authorization_schema_version": ROLLING_ORIGIN_AUTHORIZATION_SCHEMA_VERSION,
        "document_type": "real_data_rolling_origin_authorization",
        "decision": "authorized", "scope": "development_rolling_origin_only",
        "authorization_id": authorization_id, "authorized_by": authorized_by,
        "issued_at_utc": issued_at_utc, "protocol_id": checked["protocol_id"],
        "manifest_sha256": checked["manifest_sha256"],
        "dataset_identity_sha256": checked["dataset_binding"]["dataset_identity_sha256"],
        "authorized_fold_ids": [spec.fold_id for spec in PREDECLARED_FOLDS],
        "excluded_2020_2022_remains_excluded": True,
        "external_2023_2025_lockbox_remains_locked": True,
        "authorizes_external_lockbox_evaluation": False,
    }
    result = dict(unsigned)
    result["document_sha256"] = _digest(unsigned)
    return validate_rolling_origin_authorization(result, manifest=checked)


def validate_rolling_origin_authorization(
    document: Mapping[str, Any], *, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate authorization hash and exact manifest/lockbox binding."""
    checked = validate_rolling_origin_manifest(manifest)
    doc = _verified(document, "document_sha256", "rolling_origin_authorization")
    keys = {
        "authorization_schema_version", "document_type", "decision", "scope",
        "authorization_id", "authorized_by", "issued_at_utc", "protocol_id",
        "manifest_sha256", "dataset_identity_sha256", "authorized_fold_ids",
        "excluded_2020_2022_remains_excluded",
        "external_2023_2025_lockbox_remains_locked",
        "authorizes_external_lockbox_evaluation", "document_sha256",
    }
    _keys(doc, keys, "rolling_origin_authorization")
    _nonempty(doc["authorization_id"], "authorization_id")
    _nonempty(doc["authorized_by"], "authorized_by")
    _validate_utc(doc["issued_at_utc"])
    expected = {
        "authorization_schema_version": ROLLING_ORIGIN_AUTHORIZATION_SCHEMA_VERSION,
        "document_type": "real_data_rolling_origin_authorization",
        "decision": "authorized", "scope": "development_rolling_origin_only",
        "authorization_id": doc["authorization_id"],
        "authorized_by": doc["authorized_by"], "issued_at_utc": doc["issued_at_utc"],
        "protocol_id": checked["protocol_id"],
        "manifest_sha256": checked["manifest_sha256"],
        "dataset_identity_sha256": checked["dataset_binding"]["dataset_identity_sha256"],
        "authorized_fold_ids": [spec.fold_id for spec in PREDECLARED_FOLDS],
        "excluded_2020_2022_remains_excluded": True,
        "external_2023_2025_lockbox_remains_locked": True,
        "authorizes_external_lockbox_evaluation": False,
    }
    observed = dict(doc)
    observed.pop("document_sha256")
    if observed != expected:
        raise RealDataRollingOriginError(
            "authorization binding/scope mismatch or external lockbox was unlocked"
        )
    return doc


def _dates(values: Sequence[Any], label: str) -> list[date]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a date sequence")
    result: list[date] = []
    for index, value in enumerate(values):
        if isinstance(value, datetime):
            item = value.date()
        elif isinstance(value, date):
            item = value
        else:
            try:
                item = date.fromisoformat(str(value)[:10])
            except (TypeError, ValueError) as exc:
                raise RealDataRollingOriginError(f"{label}[{index}] is invalid") from exc
        result.append(item)
    if not result:
        raise RealDataRollingOriginError(f"{label} must not be empty")
    if any(right <= left for left, right in zip(result, result[1:])):
        raise RealDataRollingOriginError(f"{label} must be strictly increasing and unique")
    return result


def validate_fold_execution_request(
    *, manifest: Mapping[str, Any], authorization_document: Mapping[str, Any],
    fold_id: str, optimization_seed: int,
    training_outcome_end: Sequence[Any], validation_outcome_end: Sequence[Any],
    preprocessing: Mapping[str, Any], target: Mapping[str, Any],
    state_initialization: Mapping[str, Any], evaluation: Mapping[str, Any],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate an execution declaration without accepting incidence values."""
    checked = validate_rolling_origin_manifest(manifest)
    authorization = validate_rolling_origin_authorization(
        authorization_document, manifest=checked
    )
    fold_map = {item["fold_id"]: item for item in checked["folds"]}
    if fold_id not in fold_map:
        raise RealDataRollingOriginError("unknown or non-predeclared fold_id")
    fold = fold_map[fold_id]
    if type(optimization_seed) is not int or optimization_seed not in checked[
        "repetition_policy"
    ]["optimization_seeds"]:
        raise RealDataRollingOriginError("seed is not a predeclared nested optimization repeat")

    train_dates = _dates(training_outcome_end, "training_outcome_end")
    val_dates = _dates(validation_outcome_end, "validation_outcome_end")
    train_start = date.fromisoformat(fold["training_period"]["start"])
    train_end = date.fromisoformat(fold["training_period"]["end_inclusive"])
    val_start = date.fromisoformat(fold["validation_period"]["start"])
    val_end = date.fromisoformat(fold["validation_period"]["end_inclusive"])
    if train_dates[0] < train_start or train_dates[-1] > train_end:
        raise RealDataRollingOriginError("training dates escape the expanding window")
    if {item.year for item in train_dates} != set(range(2014, train_end.year + 1)):
        raise RealDataRollingOriginError("training dates do not cover every training year")
    if val_dates[0] < val_start or val_dates[-1] > val_end or {
        item.year for item in val_dates
    } != {val_start.year}:
        raise RealDataRollingOriginError("validation dates escape the declared validation year")
    if train_dates[-1] >= val_dates[0]:
        raise RealDataRollingOriginError("training/validation dates overlap or are out of order")
    for item in train_dates + val_dates:
        if date(2020, 1, 1) <= item <= date(2022, 12, 31):
            raise RealDataRollingOriginError("2020-2022 is fully excluded")
        if date(2023, 1, 1) <= item <= date(2025, 12, 31):
            raise RealDataRollingOriginError("2023-2025 external lockbox leakage")

    expected_sections = {
        "preprocessing": fold["preprocessing"],
        "target": checked["target_policy"],
        "state_initialization": fold["state_initialization"],
        "evaluation": fold["evaluation"],
        "selection": {
            "fold_id": fold_id,
            "temporal_unit": "calendar_year_validation_fold",
            "optimization_seed_role": "nested_repeated_optimization_within_fold",
            "excluded_2020_2022_used": False,
            "external_2023_2025_lockbox_used": False,
        },
    }
    observed_sections = {
        "preprocessing": preprocessing, "target": target,
        "state_initialization": state_initialization, "evaluation": evaluation,
        "selection": selection,
    }
    error_messages = {
        "preprocessing": "preprocessing must be fold-local and training-only",
        "target": "raw weekly target is required; smoothed target is forbidden",
        "state_initialization": "validation/future incidence state anchoring is forbidden",
        "evaluation": "continuous single-shooting from the training initial state is required",
        "selection": "excluded/external data cannot participate in fold selection",
    }
    for name, expected in expected_sections.items():
        observed = observed_sections[name]
        _keys(observed, set(expected), f"execution.{name}")
        if dict(observed) != expected:
            raise RealDataRollingOriginError(error_messages[name])

    unsigned = {
        "fold_execution_schema_version": FOLD_EXECUTION_SCHEMA_VERSION,
        "protocol_id": checked["protocol_id"],
        "manifest_sha256": checked["manifest_sha256"],
        "authorization_document_sha256": authorization["document_sha256"],
        "fold_id": fold_id, "optimization_seed": optimization_seed,
        "training_outcome_date_count": len(train_dates),
        "training_outcome_first": train_dates[0].isoformat(),
        "training_outcome_last": train_dates[-1].isoformat(),
        "validation_outcome_date_count": len(val_dates),
        "validation_outcome_first": val_dates[0].isoformat(),
        "validation_outcome_last": val_dates[-1].isoformat(),
        "preprocessing": _copy(dict(preprocessing)),
        "target": _copy(dict(target)),
        "state_initialization": _copy(dict(state_initialization)),
        "evaluation": _copy(dict(evaluation)),
        "selection": _copy(dict(selection)),
    }
    result = dict(unsigned)
    result["execution_contract_sha256"] = _digest(unsigned)
    return result


__all__ = [
    "DEVELOPMENT_SEGMENT_ID", "DEVELOPMENT_TRAJECTORY_ID",
    "EXCLUDED_SEGMENT_ID", "EXTERNAL_LOCKBOX_SEGMENT_ID",
    "EXTERNAL_LOCKBOX_TRAJECTORY_ID", "FOLD_EXECUTION_SCHEMA_VERSION",
    "PIPELINE_VERSION", "PREDECLARED_FOLDS", "PRIMARY_TARGET_ARRAY",
    "PRIMARY_TARGET_ROLE", "ROLLING_ORIGIN_AUTHORIZATION_SCHEMA_VERSION",
    "ROLLING_ORIGIN_SCHEMA_VERSION", "RealDataRollingOriginError",
    "RollingOriginFold", "SINGLE_SHOOTING_MODE", "SUPPORTED_REPRESENTATIONS",
    "build_rolling_origin_authorization", "build_rolling_origin_manifest",
    "validate_fold_execution_request", "validate_rolling_origin_authorization",
    "validate_rolling_origin_manifest",
]
