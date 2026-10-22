"""Fail-closed model loader for Hong Kong ``daily_multiscale_v2`` artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib, json, math, os, re, stat
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np

PIPELINE_VERSION = "daily_multiscale_v2"
DATASET_SCHEMA_VERSION = 2
LOADER_CONTRACT_SCHEMA_VERSION = 2
LOADER_NAME = "daily_multiscale_v2_fail_closed"
SUPPORTED_REPRESENTATIONS = ("lag_week_rich_summary", "daily_raw")
EXPECTED_LAG_ORDER = (4, 3, 2, 1)
EXPECTED_MODEL_VARIABLES = ("Temp", "AH", "SO2", "NO2", "RSP", "O3", "UV_Index")
EXPECTED_MODEL_FEATURES = (
    "Temp_mean", "Temp_min", "Temp_range", "AH_mean", "AH_min", "AH_range",
    "SO2_mean", "SO2_max", "NO2_mean", "NO2_max", "RSP_mean", "RSP_max",
    "O3_mean", "O3_max", "UV_Index_mean", "UV_Index_max",
)
EXPECTED_STRAINS = ("H1", "H3", "B")
EXPECTED_TARGET_COLUMNS = tuple(
    f"Incidence_{s}_proportion_raw" for s in EXPECTED_STRAINS
)
EXPECTED_SMOOTHED_COLUMNS = tuple(
    f"Incidence_{s}_proportion_smoothed_sigma1" for s in EXPECTED_STRAINS
)
PRIMARY_TARGET_ARRAY = "incidence_proportion_raw"
SMOOTHED_SENSITIVITY_ARRAY = "incidence_proportion_smoothed_sigma1"
FORMAL_TARGET_ALLOWED_USES = (
    "training", "early_stopping", "checkpoint_selection", "rho_fitting", "primary_metrics",
)
SMOOTHED_ALLOWED_USES = (
    "retrospective_visualization", "explicitly_labeled_sensitivity_analysis",
)
SMOOTHED_FORBIDDEN_USES = FORMAL_TARGET_ALLOWED_USES
EXPECTED_ALIASES = {
    "Incidence_H1": "Incidence_H1_proportion_raw",
    "Incidence_H3": "Incidence_H3_proportion_raw",
    "Incidence_B": "Incidence_B_proportion_raw",
    "incidence": "incidence_proportion_raw",
    "weekly_features": "window_summary_features",
    "weekly_features_z": "window_summary_features_z",
}
EXPECTED_SEGMENTS = {
    "hk_2014_2019": ("train", "hk_trajectory_2014_2019"),
    "covid_policy_2020_2022": ("excluded", ""),
    "hk_2023_2025": ("validation", "hk_trajectory_2023_2025"),
}
FILES = {
    "daily_csv": "daily_environment_daily_multiscale_v2.csv",
    "weekly_csv": "weekly_environment_daily_multiscale_v2.csv",
    "windows_npz": "exposure_windows_daily_multiscale_v2.npz",
    "dataset_manifest_json": "dataset_manifest_daily_multiscale_v2.json",
    "qc_summary_json": "qc_summary_daily_multiscale_v2.json",
    "sha256_manifest_json": "sha256_manifest_daily_multiscale_v2.json",
}
# This non-authoritative certification record was intentionally emitted next to
# the immutable v2 artifacts.  It is neither a model input nor part of the
# dataset identity/hash manifest.  Keep this exception exact and fail closed
# for every other unexpected file.
OPTIONAL_SIDECAR_FILES = frozenset({
    "hard_rk4_interface_certification_raw_primary_v2.json",
})
DATASET_KEYS = {"daily_csv", "weekly_csv", "windows_npz", "qc_summary_json"}
SHA_KEYS = DATASET_KEYS | {"dataset_manifest_json"}
NPZ_KEYS = {
    "outcome_end", "window_start", "window_end", "segment_id", "segment_role",
    "trajectory_id", "model_variable_names", "model_feature_names",
    "lag_week_numbers_chronological", "daily_window_values", "daily_window_values_z",
    "daily_window_observed", "daily_window_imputed", "daily_window_source_available",
    "lag_week_summary_features", "lag_week_summary_features_z", "window_summary_features",
    "window_summary_features_z", "incidence_per_1000_raw", "incidence_proportion_raw",
    "incidence_proportion_smoothed_sigma1", "weekly_features", "weekly_features_z",
    "incidence", "model_eligible", "preprocessing_valid", "hard_rk4_migration_ready",
}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")

class DailyMultiscaleLoaderError(ValueError):
    """Raised whenever the immutable model-input contract is violated."""

@dataclass(frozen=True)
class DailyMultiscaleTrajectory:
    segment_id: str
    role: str
    trajectory_id: str
    outcome_end: np.ndarray
    window_start: np.ndarray
    window_end: np.ndarray
    features_raw: np.ndarray
    features_z: np.ndarray
    incidence: np.ndarray
    source_row_indices: np.ndarray

    @property
    def dates(self) -> np.ndarray:
        return self.outcome_end

    @property
    def n_weeks(self) -> int:
        return int(len(self.outcome_end))

    def to_torch(self, *, device: Any = "cpu") -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise DailyMultiscaleLoaderError("PyTorch is required by to_torch().") from exc
        return {
            "env_seq_raw_tensor": torch.tensor(np.array(self.features_raw), dtype=torch.float32, device=device),
            "env_seq_tensor": torch.tensor(np.array(self.features_z), dtype=torch.float32, device=device),
            "incidence_tensor": torch.tensor(np.array(self.incidence), dtype=torch.float32, device=device),
            "dates": np.array(self.outcome_end), "segment_id": self.segment_id,
            "role": self.role, "trajectory_id": self.trajectory_id, "device": device,
        }

@dataclass(frozen=True)
class DailyMultiscaleDataset:
    dataset_dir: Path
    representation: str
    feature_order: tuple[str, ...]
    lag_order: tuple[int, ...]
    scaler: Mapping[str, Any]
    train: DailyMultiscaleTrajectory
    validation: DailyMultiscaleTrajectory
    dataset_identity: Mapping[str, Any]
    checkpoint_contract: Mapping[str, Any]

    @property
    def trajectories(self) -> tuple[DailyMultiscaleTrajectory, DailyMultiscaleTrajectory]:
        return self.train, self.validation

    def checkpoint_ready_contract(self) -> dict[str, Any]:
        return json.loads(_canonical(self.checkpoint_contract))

def _dup(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DailyMultiscaleLoaderError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out

def _constant(value: str) -> None:
    raise DailyMultiscaleLoaderError(f"non-finite JSON constant: {value}")

def _json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_dup, parse_constant=_constant)
    except DailyMultiscaleLoaderError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DailyMultiscaleLoaderError(f"invalid JSON {path.name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise DailyMultiscaleLoaderError(f"{path.name} must contain an object")
    return obj

def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise DailyMultiscaleLoaderError(f"cannot hash {path.name}: {exc}") from exc
    return digest.hexdigest()

def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()

def _reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError as exc:
        raise DailyMultiscaleLoaderError(f"cannot stat {path}: {exc}") from exc
    return path.is_symlink() or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )

def _regular(path: Path) -> None:
    if not path.exists() or _reparse(path) or not path.is_file():
        raise DailyMultiscaleLoaderError(f"missing or unsafe regular artifact: {path.name}")

def _keys(obj: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(obj) != expected:
        raise DailyMultiscaleLoaderError(
            f"{label} keys mismatch; missing={sorted(expected-set(obj))}, extra={sorted(set(obj)-expected)}"
        )

def _bool(value: Any, expected: bool, label: str) -> None:
    if type(value) is not bool or value is not expected:
        raise DailyMultiscaleLoaderError(f"{label} must be exactly {expected}")

def _int(value: Any, expected: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise DailyMultiscaleLoaderError(f"{label} must be integer {expected}")

def _entry(entry: Any, key: str) -> tuple[str, int]:
    if not isinstance(entry, dict):
        raise DailyMultiscaleLoaderError(f"hash entry {key} must be an object")
    _keys(entry, {"filename", "sha256", "size_bytes"}, f"hash entry {key}")
    if entry["filename"] != FILES[key]:
        raise DailyMultiscaleLoaderError(f"filename mismatch for {key}")
    if not isinstance(entry["sha256"], str) or not HASH_RE.fullmatch(entry["sha256"]):
        raise DailyMultiscaleLoaderError(f"invalid SHA256 for {key}")
    size = entry["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise DailyMultiscaleLoaderError(f"invalid size for {key}")
    return entry["sha256"], size

def _verify_manifests(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Hash all five bound artifacts before the NPZ is ever opened."""
    outer = _json(root / FILES["sha256_manifest_json"])
    _keys(outer, {"algorithm", "artifacts", "pipeline_version"}, "SHA manifest")
    if outer["algorithm"] != "sha256" or outer["pipeline_version"] != PIPELINE_VERSION:
        raise DailyMultiscaleLoaderError("invalid SHA manifest header")
    if not isinstance(outer["artifacts"], dict):
        raise DailyMultiscaleLoaderError("SHA artifacts must be an object")
    _keys(outer["artifacts"], SHA_KEYS, "SHA artifacts")
    verified: dict[str, Any] = {}
    for key in sorted(SHA_KEYS):
        expected_hash, expected_size = _entry(outer["artifacts"][key], key)
        path = root / FILES[key]
        _regular(path)
        if path.stat().st_size != expected_size or _hash(path) != expected_hash:
            raise DailyMultiscaleLoaderError(f"artifact hash/size mismatch: {path.name}")
        verified[key] = dict(outer["artifacts"][key])
    manifest = _json(root / FILES["dataset_manifest_json"])
    return outer, manifest, verified

def _scaler(value: Any, order: Sequence[str], label: str) -> None:
    if not isinstance(value, dict) or value.get("fit_segment") != "hk_2014_2019":
        raise DailyMultiscaleLoaderError(f"invalid train-only scaler: {label}")
    params = value.get("parameters")
    if not isinstance(params, dict) or set(params) != set(order):
        raise DailyMultiscaleLoaderError(f"scaler feature set mismatch: {label}")
    for name in order:
        item = params[name]
        if not isinstance(item, dict) or set(item) != {"mean", "std"}:
            raise DailyMultiscaleLoaderError(f"invalid scaler entry: {name}")
        mean, std = item["mean"], item["std"]
        if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean):
            raise DailyMultiscaleLoaderError(f"invalid scaler mean: {name}")
        if isinstance(std, bool) or not isinstance(std, (int, float)) or not math.isfinite(std) or std <= 0:
            raise DailyMultiscaleLoaderError(f"invalid scaler std: {name}")

def _validate_manifest(manifest: Mapping[str, Any], outer: Mapping[str, Any]) -> None:
    top = {"artifacts", "code_files", "generated_at_utc", "hard_rk4_migration_ready",
           "parameters", "pipeline_version", "preprocessing_valid", "schema_version", "source_files"}
    _keys(manifest, top, "dataset manifest")
    if manifest["pipeline_version"] != PIPELINE_VERSION:
        raise DailyMultiscaleLoaderError("dataset pipeline mismatch")
    _int(manifest["schema_version"], 2, "dataset schema_version")
    _bool(manifest["preprocessing_valid"], True, "dataset preprocessing_valid")
    # Immutable v2 was emitted before this loader; readiness is asserted by the
    # loader contract after validation, while this source flag remains false.
    _bool(manifest["hard_rk4_migration_ready"], False, "dataset hard_rk4_migration_ready")
    if not isinstance(manifest["source_files"], list) or not manifest["source_files"]:
        raise DailyMultiscaleLoaderError("source provenance is absent")
    if not isinstance(manifest["code_files"], list) or not manifest["code_files"]:
        raise DailyMultiscaleLoaderError("code provenance is absent")
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, dict):
        raise DailyMultiscaleLoaderError("dataset artifacts must be an object")
    _keys(artifacts, DATASET_KEYS, "dataset artifacts")
    for key in DATASET_KEYS:
        _entry(artifacts[key], key)
        if artifacts[key] != outer["artifacts"][key]:
            raise DailyMultiscaleLoaderError(f"manifest disagreement for {key}")

    p = manifest["parameters"]
    if not isinstance(p, dict):
        raise DailyMultiscaleLoaderError("parameters must be an object")
    if p.get("pipeline_version") != PIPELINE_VERSION:
        raise DailyMultiscaleLoaderError("parameter pipeline mismatch")
    _int(p.get("schema_version"), 2, "parameters.schema_version")
    _bool(p.get("preprocessing_valid"), True, "parameters.preprocessing_valid")
    _bool(p.get("hard_rk4_migration_ready"), False, "parameters.hard_rk4_migration_ready")
    if p.get("environment_resolution") != "daily" or p.get("outcome_resolution") != "weekly":
        raise DailyMultiscaleLoaderError("daily-environment/weekly-outcome contract mismatch")
    if p.get("daily_incidence_created") is not False or p.get("rk4_time_step_changed") is not False:
        raise DailyMultiscaleLoaderError("synthetic daily incidence or changed RK4 step is forbidden")
    for key, expected in (("lookback_days", 28), ("biological_lag_weeks", 1),
                          ("window_start_offset_days", 34), ("window_end_offset_days", 7)):
        _int(p.get(key), expected, f"parameters.{key}")
    if tuple(p.get("model_variables", ())) != EXPECTED_MODEL_VARIABLES:
        raise DailyMultiscaleLoaderError("model variable order mismatch")
    if tuple(p.get("model_feature_names", ())) != EXPECTED_MODEL_FEATURES:
        raise DailyMultiscaleLoaderError("model feature order mismatch")
    if tuple(p.get("lag_week_numbers_chronological", ())) != EXPECTED_LAG_ORDER:
        raise DailyMultiscaleLoaderError("manifest lag order mismatch")
    if p.get("compatibility_aliases") != EXPECTED_ALIASES:
        raise DailyMultiscaleLoaderError("alias ambiguity or canonical alias mismatch")

    target = p.get("target_contract")
    expected_target_keys = {
        "strains", "per_1000_raw_columns", "proportion_raw_columns",
        "formal_training_target_array", "formal_training_target_columns",
        "formal_training_target_unit", "formal_training_target_transform",
        "formal_training_allowed_uses", "per_1000_to_proportion_divisor",
        "retrospective_smoothed_artifact",
    }
    if not isinstance(target, dict):
        raise DailyMultiscaleLoaderError("target contract must be an object")
    _keys(target, expected_target_keys, "target contract")
    if tuple(target["strains"]) != EXPECTED_STRAINS:
        raise DailyMultiscaleLoaderError("target strain contract mismatch")
    expected_per_1000 = tuple(f"Incidence_{s}_per_1000_raw" for s in EXPECTED_STRAINS)
    if tuple(target["per_1000_raw_columns"]) != expected_per_1000:
        raise DailyMultiscaleLoaderError("per-1000 raw target columns mismatch")
    if tuple(target["proportion_raw_columns"]) != EXPECTED_TARGET_COLUMNS:
        raise DailyMultiscaleLoaderError("raw proportion target columns mismatch")
    if target["formal_training_target_array"] != PRIMARY_TARGET_ARRAY:
        raise DailyMultiscaleLoaderError("formal target must be raw weekly incidence proportion")
    if tuple(target["formal_training_target_columns"]) != EXPECTED_TARGET_COLUMNS:
        raise DailyMultiscaleLoaderError("formal target columns must be raw weekly incidence proportion")
    if target["formal_training_target_unit"] != "population proportion per epidemiological week":
        raise DailyMultiscaleLoaderError("formal target unit mismatch")
    if target["formal_training_target_transform"] != "none":
        raise DailyMultiscaleLoaderError("formal raw target must not be smoothed or transformed")
    if tuple(target["formal_training_allowed_uses"]) != FORMAL_TARGET_ALLOWED_USES:
        raise DailyMultiscaleLoaderError("formal target use policy mismatch")
    if target["per_1000_to_proportion_divisor"] != 1000.0:
        raise DailyMultiscaleLoaderError("incidence unit conversion mismatch")
    smoothed = target["retrospective_smoothed_artifact"]
    if not isinstance(smoothed, dict):
        raise DailyMultiscaleLoaderError("smoothed target policy must be an object")
    _keys(smoothed, {"array", "columns", "status", "allowed_uses", "forbidden_uses", "smoothing"},
          "smoothed target policy")
    if smoothed["array"] != SMOOTHED_SENSITIVITY_ARRAY or tuple(smoothed["columns"]) != EXPECTED_SMOOTHED_COLUMNS:
        raise DailyMultiscaleLoaderError("smoothed artifact identity mismatch")
    if smoothed["status"] != "retrospective_visualization_or_explicitly_labeled_sensitivity_only":
        raise DailyMultiscaleLoaderError("smoothed artifact status permits formal model use")
    if tuple(smoothed["allowed_uses"]) != SMOOTHED_ALLOWED_USES:
        raise DailyMultiscaleLoaderError("smoothed artifact allowed-use policy mismatch")
    if tuple(smoothed["forbidden_uses"]) != SMOOTHED_FORBIDDEN_USES:
        raise DailyMultiscaleLoaderError("smoothed artifact forbidden-use policy mismatch")
    smoothing = smoothed["smoothing"]
    expected_smoothing = {
        "method": "scipy.ndimage.gaussian_filter1d",
        "sigma_weeks": 1.0,
        "boundary_mode": "reflect (SciPy default)",
        "grouping": "independent per segment/trajectory; never across COVID",
        "temporal_support": "two-sided; includes future neighbouring weeks",
        "post_transform": "clip lower bound at zero",
    }
    if smoothing != expected_smoothing:
        raise DailyMultiscaleLoaderError("smoothed artifact transform/provenance mismatch")

    reps = p.get("representations")
    if not isinstance(reps, dict) or set(reps) != {"daily", "lag_week_rich_summary", "whole_window_summary"}:
        raise DailyMultiscaleLoaderError("representation schema mismatch")
    if reps["daily"] != {"array": "daily_window_values", "feature_order": list(EXPECTED_MODEL_VARIABLES),
                          "shape": ["N", 28, 7], "z_array": "daily_window_values_z"}:
        raise DailyMultiscaleLoaderError("daily representation mismatch")
    if reps["lag_week_rich_summary"] != {
        "array": "lag_week_summary_features", "days_per_token": 7,
        "feature_order": list(EXPECTED_MODEL_FEATURES), "lag_order": list(EXPECTED_LAG_ORDER),
        "shape": ["N", 4, 16], "z_array": "lag_week_summary_features_z"}:
        raise DailyMultiscaleLoaderError("rich-summary representation mismatch")
    scalers = p.get("scalers")
    if not isinstance(scalers, dict):
        raise DailyMultiscaleLoaderError("scalers missing")
    _scaler(scalers.get("daily_variables"), EXPECTED_MODEL_VARIABLES, "daily_variables")
    _scaler(scalers.get("lag_week_summary_features"), EXPECTED_MODEL_FEATURES, "lag_week_summary_features")

def _validate_qc(qc: Mapping[str, Any], n: int | None = None) -> None:
    if qc.get("pipeline_version") != PIPELINE_VERSION:
        raise DailyMultiscaleLoaderError("QC pipeline mismatch")
    _bool(qc.get("preprocessing_valid"), True, "QC preprocessing_valid")
    _bool(qc.get("hard_rk4_migration_ready"), False, "QC hard_rk4_migration_ready")
    if n is not None:
        _int(qc.get("weekly_row_count"), n, "QC weekly_row_count")
    summary = qc.get("segment_summary")
    if not isinstance(summary, dict) or set(summary) != set(EXPECTED_SEGMENTS):
        raise DailyMultiscaleLoaderError("QC segment set mismatch")
    for sid, (role, trajectory) in EXPECTED_SEGMENTS.items():
        item = summary[sid]
        if not isinstance(item, dict) or item.get("role") != role or item.get("trajectory_id") != (trajectory or None):
            raise DailyMultiscaleLoaderError(f"QC metadata mismatch for {sid}")
        if role == "excluded" and item.get("eligible_week_count") != 0:
            raise DailyMultiscaleLoaderError("QC marks excluded rows eligible")

def _dates(values: np.ndarray, label: str) -> tuple[np.ndarray, list[date]]:
    if values.ndim != 1 or values.dtype.kind not in {"U", "S"}:
        raise DailyMultiscaleLoaderError(f"{label} must be a string vector")
    parsed: list[date] = []
    strings: list[str] = []
    for raw in values.tolist():
        value = raw.decode("ascii") if isinstance(raw, bytes) else raw
        try:
            item = date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise DailyMultiscaleLoaderError(f"invalid ISO date in {label}: {value!r}") from exc
        if value != item.isoformat():
            raise DailyMultiscaleLoaderError(f"non-canonical date in {label}: {value!r}")
        parsed.append(item); strings.append(value)
    return np.asarray(strings, dtype="datetime64[D]"), parsed

def _shape(array: np.ndarray, expected: tuple[int, ...], label: str) -> None:
    if array.shape != expected:
        raise DailyMultiscaleLoaderError(f"{label} shape mismatch: {array.shape} != {expected}")

def _finite(array: np.ndarray, label: str) -> None:
    try:
        valid = np.isfinite(array).all()
    except TypeError as exc:
        raise DailyMultiscaleLoaderError(f"{label} must be numeric") from exc
    if not bool(valid):
        raise DailyMultiscaleLoaderError(f"{label} contains NaN/Inf after eligibility filtering")

def _close(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=False):
        raise DailyMultiscaleLoaderError(f"{label} mismatch")

def _standardize(raw: np.ndarray, scaler: Mapping[str, Any], order: Sequence[str]) -> np.ndarray:
    p = scaler["parameters"]
    mean = np.asarray([p[x]["mean"] for x in order], dtype=np.float64)
    std = np.asarray([p[x]["std"] for x in order], dtype=np.float64)
    return (raw - mean) / std

def _summaries(daily: np.ndarray) -> np.ndarray:
    values = daily.reshape(len(daily), 4, 7, 7)
    out = np.empty((len(daily), 4, 16), dtype=np.float64)
    vi = {x: i for i, x in enumerate(EXPECTED_MODEL_VARIABLES)}
    fi = {x: i for i, x in enumerate(EXPECTED_MODEL_FEATURES)}
    for variable in EXPECTED_MODEL_VARIABLES:
        x = values[..., vi[variable]]
        stats = ({f"{variable}_mean": x.mean(2), f"{variable}_min": x.min(2),
                  f"{variable}_range": x.max(2)-x.min(2)} if variable in {"Temp", "AH"}
                 else {f"{variable}_mean": x.mean(2), f"{variable}_max": x.max(2)})
        for name, value in stats.items():
            out[..., fi[name]] = value
    return out

def _readonly(value: np.ndarray, dtype: Any | None = None) -> np.ndarray:
    out = np.array(value, dtype=dtype, copy=True); out.setflags(write=False); return out

def _date_contract(t: DailyMultiscaleTrajectory) -> dict[str, Any]:
    dates = {
        "outcome_end": np.datetime_as_string(t.outcome_end, unit="D").tolist(),
        "window_start": np.datetime_as_string(t.window_start, unit="D").tolist(),
        "window_end": np.datetime_as_string(t.window_end, unit="D").tolist(),
    }
    return {"segment_id": t.segment_id, "role": t.role, "trajectory_id": t.trajectory_id,
            "row_count": t.n_weeks, "outcome_start": dates["outcome_end"][0],
            "outcome_end": dates["outcome_end"][-1], "dates": dates, "dates_sha256": _digest(dates)}

def _extract(path: Path, manifest: Mapping[str, Any], qc: Mapping[str, Any], representation: str):
    try:
        context = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise DailyMultiscaleLoaderError(f"cannot open validated NPZ: {exc}") from exc
    with context as archive:
        if set(archive.files) != NPZ_KEYS:
            raise DailyMultiscaleLoaderError(
                f"NPZ schema mismatch; missing={sorted(NPZ_KEYS-set(archive.files))}, extra={sorted(set(archive.files)-NPZ_KEYS)}"
            )
        a = {name: np.array(archive[name]) for name in archive.files}
    for flag, expected in (("preprocessing_valid", True), ("hard_rk4_migration_ready", False)):
        if a[flag].shape != () or a[flag].dtype.kind != "b" or bool(a[flag].item()) is not expected:
            raise DailyMultiscaleLoaderError(f"invalid NPZ scalar flag: {flag}")

    outcome, outcome_py = _dates(a["outcome_end"], "outcome_end")
    starts, starts_py = _dates(a["window_start"], "window_start")
    ends, ends_py = _dates(a["window_end"], "window_end")
    n = len(outcome_py)
    if not n: raise DailyMultiscaleLoaderError("empty weekly dataset")
    _validate_qc(qc, n)
    for name in ("segment_id", "segment_role", "trajectory_id", "model_eligible"):
        _shape(a[name], (n,), name)
    if a["model_eligible"].dtype.kind != "b":
        raise DailyMultiscaleLoaderError("model_eligible must be boolean")
    for name in ("segment_id", "segment_role", "trajectory_id"):
        if a[name].dtype.kind not in {"U", "S"}:
            raise DailyMultiscaleLoaderError(f"{name} must be strings")
    _shape(a["model_variable_names"], (7,), "model_variable_names")
    _shape(a["model_feature_names"], (16,), "model_feature_names")
    _shape(a["lag_week_numbers_chronological"], (4,), "lag order")
    if tuple(a["model_variable_names"].tolist()) != EXPECTED_MODEL_VARIABLES:
        raise DailyMultiscaleLoaderError("NPZ variable order mismatch")
    if tuple(a["model_feature_names"].tolist()) != EXPECTED_MODEL_FEATURES:
        raise DailyMultiscaleLoaderError("NPZ feature order mismatch")
    if tuple(int(x) for x in a["lag_week_numbers_chronological"]) != EXPECTED_LAG_ORDER:
        raise DailyMultiscaleLoaderError("NPZ lag order mismatch")

    shapes = {"daily_window_values": (n,28,7), "daily_window_values_z": (n,28,7),
      "daily_window_observed": (n,28,7), "daily_window_imputed": (n,28,7),
      "daily_window_source_available": (n,28,7), "lag_week_summary_features": (n,4,16),
      "lag_week_summary_features_z": (n,4,16), "window_summary_features": (n,16),
      "window_summary_features_z": (n,16), "incidence_per_1000_raw": (n,3),
      "incidence_proportion_raw": (n,3), "incidence_proportion_smoothed_sigma1": (n,3),
      "weekly_features": (n,16), "weekly_features_z": (n,16), "incidence": (n,3)}
    for name, expected in shapes.items(): _shape(a[name], expected, name)
    for name in ("daily_window_observed", "daily_window_imputed", "daily_window_source_available"):
        if a[name].dtype.kind != "b": raise DailyMultiscaleLoaderError(f"{name} must be boolean")

    sid, roles, tids = (a[x].astype(str) for x in ("segment_id", "segment_role", "trajectory_id"))
    eligible = a["model_eligible"].astype(bool, copy=False)
    if set(sid) != set(EXPECTED_SEGMENTS): raise DailyMultiscaleLoaderError("segment set mismatch")
    if len(set(outcome.tolist())) != n: raise DailyMultiscaleLoaderError("duplicate outcome dates")
    for segment, (role, trajectory) in EXPECTED_SEGMENTS.items():
        mask = sid == segment
        if not mask.any() or set(roles[mask]) != {role} or set(tids[mask]) != {trajectory}:
            raise DailyMultiscaleLoaderError(f"segment metadata mismatch: {segment}")
        indices = np.flatnonzero(mask)
        if not np.array_equal(indices, np.arange(indices[0], indices[-1]+1)):
            raise DailyMultiscaleLoaderError(f"interleaved segment: {segment}")
        d = [outcome_py[i] for i in indices]
        if any(y-x != timedelta(days=7) for x,y in zip(d,d[1:])):
            raise DailyMultiscaleLoaderError(f"non-7-day segment continuity: {segment}")
        if role == "excluded" and eligible[mask].any():
            raise DailyMultiscaleLoaderError("excluded rows marked model_eligible")
    if set(roles[eligible]) != {"train", "validation"}:
        raise DailyMultiscaleLoaderError("eligible roles contain excluded/unknown rows")
    for i in range(n):
        if starts_py[i] != outcome_py[i]-timedelta(days=34) or ends_py[i] != outcome_py[i]-timedelta(days=7):
            raise DailyMultiscaleLoaderError(f"biological lag/date mismatch at row {i}")

    # Required ordering: filter first, then assess finite model values. Ineligible
    # boundary/COVID rows may legitimately retain NaNs and are never returned.
    names = ("daily_window_values", "daily_window_values_z", "lag_week_summary_features",
             "lag_week_summary_features_z", "window_summary_features", "window_summary_features_z",
             "incidence_per_1000_raw", "incidence_proportion_raw",
             "incidence_proportion_smoothed_sigma1", "weekly_features", "weekly_features_z", "incidence")
    selected = {name: a[name][eligible] for name in names}
    if not eligible.any(): raise DailyMultiscaleLoaderError("no eligible rows")
    for name, value in selected.items(): _finite(value, name)
    observed, imputed, available = (a[x][eligible] for x in
        ("daily_window_observed", "daily_window_imputed", "daily_window_source_available"))
    if not available.all() or (observed & imputed).any() or not (observed | imputed).all():
        raise DailyMultiscaleLoaderError("ambiguous/unavailable daily provenance in eligible rows")

    p = manifest["parameters"]; ds = p["scalers"]["daily_variables"]
    rs = p["scalers"]["lag_week_summary_features"]
    _close(selected["daily_window_values_z"], _standardize(selected["daily_window_values"], ds, EXPECTED_MODEL_VARIABLES), "daily z")
    _close(selected["lag_week_summary_features_z"], _standardize(selected["lag_week_summary_features"], rs, EXPECTED_MODEL_FEATURES), "rich z")
    _close(selected["lag_week_summary_features"], _summaries(selected["daily_window_values"]), "daily-to-lag ordering")
    _close(selected["weekly_features"], selected["window_summary_features"], "weekly alias")
    _close(selected["weekly_features_z"], selected["window_summary_features_z"], "weekly z alias")
    _close(selected["incidence"], selected[PRIMARY_TARGET_ARRAY], "incidence alias")
    _close(selected["incidence_per_1000_raw"]/1000.0, selected[PRIMARY_TARGET_ARRAY], "incidence units")
    if (selected[PRIMARY_TARGET_ARRAY] < 0).any():
        raise DailyMultiscaleLoaderError("negative raw formal incidence target")
    if (selected[SMOOTHED_SENSITIVITY_ARRAY] < 0).any():
        raise DailyMultiscaleLoaderError("negative retrospective smoothed artifact")

    if representation == "lag_week_rich_summary":
        raw_name, z_name, order, scaler = "lag_week_summary_features", "lag_week_summary_features_z", EXPECTED_MODEL_FEATURES, rs
    else:
        raw_name, z_name, order, scaler = "daily_window_values", "daily_window_values_z", EXPECTED_MODEL_VARIABLES, ds

    def trajectory(segment: str) -> DailyMultiscaleTrajectory:
        role, tid = EXPECTED_SEGMENTS[segment]; mask = eligible & (sid == segment); indices = np.flatnonzero(mask)
        if not len(indices): raise DailyMultiscaleLoaderError(f"no eligible rows: {segment}")
        d = [outcome_py[i] for i in indices]
        if any(y-x != timedelta(days=7) for x,y in zip(d,d[1:])):
            raise DailyMultiscaleLoaderError(f"non-7-day eligible trajectory: {segment}")
        return DailyMultiscaleTrajectory(
            segment, role, tid, _readonly(outcome[mask]), _readonly(starts[mask]), _readonly(ends[mask]),
            _readonly(a[raw_name][mask], np.float64), _readonly(a[z_name][mask], np.float64),
            _readonly(a[PRIMARY_TARGET_ARRAY][mask], np.float64), _readonly(indices, np.int64))
    train, validation = trajectory("hk_2014_2019"), trajectory("hk_2023_2025")
    if train.trajectory_id == validation.trajectory_id or train.outcome_end[-1] >= validation.outcome_end[0]:
        raise DailyMultiscaleLoaderError("train and validation trajectories were joined/overlapped")
    return train, validation, tuple(order), scaler

def load_daily_multiscale_v2(dataset_dir: os.PathLike[str] | str, *, representation: str) -> DailyMultiscaleDataset:
    """Validate and load two independent trajectories.

    ``representation`` has no default and accepts only ``lag_week_rich_summary``
    or ``daily_raw``.  The only returned target is the raw weekly population
    proportion.  The two-sided smoothed artifact is validated for provenance but
    is never returned to model code, rho fitting, selection, or primary metrics.
    """
    if representation not in SUPPORTED_REPRESENTATIONS:
        raise DailyMultiscaleLoaderError(
            f"representation must be explicitly one of {SUPPORTED_REPRESENTATIONS}; got {representation!r}"
        )
    root = Path(dataset_dir).expanduser()
    if not root.exists() or not root.is_dir() or _reparse(root):
        raise DailyMultiscaleLoaderError("dataset_dir must be an existing non-reparse directory")
    root = root.resolve(strict=True)
    expected = set(FILES.values())
    actual = {x.name for x in root.iterdir() if x.is_file() or x.is_symlink()}
    allowed = expected | set(OPTIONAL_SIDECAR_FILES)
    if not expected.issubset(actual) or not actual.issubset(allowed):
        raise DailyMultiscaleLoaderError(
            f"dataset file set mismatch; missing={sorted(expected-actual)}, extra={sorted(actual-allowed)}"
        )
    for filename in expected:
        _regular(root / filename)
    # The allowed sidecar is checked only for filesystem safety.  It is not
    # parsed, hashed, or exposed to model code, so it cannot alter the frozen
    # data identity, scaler, targets, selection, or reported metrics.
    for filename in set(OPTIONAL_SIDECAR_FILES) & actual:
        _regular(root / filename)

    outer, manifest, verified = _verify_manifests(root)
    _validate_manifest(manifest, outer)
    qc = _json(root / FILES["qc_summary_json"])
    _validate_qc(qc)
    train, validation, feature_order, scaler = _extract(
        root / FILES["windows_npz"], manifest, qc, representation)

    hashes = {key: dict(value) for key, value in sorted(verified.items())}
    sha_path = root / FILES["sha256_manifest_json"]
    hashes["sha256_manifest_json"] = {"filename": sha_path.name, "sha256": _hash(sha_path),
                                      "size_bytes": sha_path.stat().st_size}
    identity_base = {"pipeline_version": PIPELINE_VERSION, "dataset_schema_version": 2,
                     "artifacts": hashes, "source_preprocessing_valid": True,
                     "source_hard_rk4_migration_ready": False}
    identity = dict(identity_base); identity["dataset_identity_sha256"] = _digest(identity_base)
    rich = representation == "lag_week_rich_summary"
    contract_base = {
        "contract_schema_version": LOADER_CONTRACT_SCHEMA_VERSION, "loader": LOADER_NAME, "pipeline_version": PIPELINE_VERSION,
        "dataset_schema_version": 2, "dataset_identity": identity, "representation": representation,
        "input_array": "lag_week_summary_features" if rich else "daily_window_values",
        "standardized_input_array": "lag_week_summary_features_z" if rich else "daily_window_values_z",
        "input_shape": ["N", 4, 16] if rich else ["N", 28, 7],
        "feature_order": list(feature_order), "lag_order": list(EXPECTED_LAG_ORDER),
        "days_per_lag_week": 7, "lookback_days": 28, "biological_lag_weeks": 1,
        "scaler_name": "lag_week_summary_features" if rich else "daily_variables", "scaler": scaler,
        "target_array": PRIMARY_TARGET_ARRAY,
        "target_columns": list(EXPECTED_TARGET_COLUMNS),
        "target_unit": manifest["parameters"]["target_contract"]["formal_training_target_unit"],
        "target_transform": "none",
        "target_allowed_uses": list(FORMAL_TARGET_ALLOWED_USES),
        "smoothed_target_policy": {
            "array": SMOOTHED_SENSITIVITY_ARRAY,
            "allowed_uses": list(SMOOTHED_ALLOWED_USES),
            "forbidden_uses": list(SMOOTHED_FORBIDDEN_USES),
            "returned_to_model": False,
        },
        "eligibility_array": "model_eligible", "eligibility_applied_before_finite_checks": True,
        "excluded_segment_policy": "reject; never returned to a model",
        "independent_trajectories": [_date_contract(train), _date_contract(validation)],
        "loader_validation_complete": True, "hard_rk4_loader_ready": True,
    }
    contract = dict(contract_base); contract["contract_sha256"] = _digest(contract_base)
    return DailyMultiscaleDataset(root, representation, feature_order, EXPECTED_LAG_ORDER,
        json.loads(_canonical(scaler)), train, validation, identity, contract)

__all__ = ["DATASET_SCHEMA_VERSION", "DailyMultiscaleDataset", "DailyMultiscaleLoaderError",
           "DailyMultiscaleTrajectory", "EXPECTED_LAG_ORDER", "LOADER_CONTRACT_SCHEMA_VERSION",
           "OPTIONAL_SIDECAR_FILES", "PIPELINE_VERSION", "SUPPORTED_REPRESENTATIONS",
           "load_daily_multiscale_v2"]
