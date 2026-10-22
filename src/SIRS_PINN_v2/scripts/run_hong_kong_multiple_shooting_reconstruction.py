"""Run a Hong Kong Hard-RK4 multiple-shooting reconstruction.

The runner loads one immutable trajectory (2014--2019 or 2023--2025), keeps
the COVID-policy gap separate, and saves incremental run artifacts. It
requires CUDA and float64. Its objective is in-sample reconstruction.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from SIRS_PINN_v2.data.abc_representations import (
    ABCRepresentationBundle,
    ABCTrajectoryInputs,
    MEAN_FEATURES,
    load_abc_representations,
)
from SIRS_PINN_v2.models.networks import (
    IndependentStrainCalendarRawLogitBetaNet,
    IndependentStrainRawLogitBetaNet,
)
from SIRS_PINN_v2.training.multiple_shooting_aux import bounded_segment_states
from SIRS_PINN_v2.training.multiple_shooting_reconstruction import (
    BETA_OUTPUT_CONTRACT_RAW_LOGIT,
    MultipleShootingReconstructionConfig,
    MultipleShootingReconstructionError,
    MultipleShootingReconstructionResult,
    train_multiple_shooting_reconstruction,
)

RUNNER_SCHEMA = "hong_kong_multiple_shooting_reconstruction_runner/v5"
ESTIMAND = "in_sample_ode_constrained_reconstruction"
TRAJECTORIES = {
    "pre_2020": "hk_trajectory_2014_2019",
    "post_2022": "hk_trajectory_2023_2025",
}
REPRESENTATIONS = ("weekly_mean", "lag_week_rich_summary")
STRAINS = ("H1", "H3", "B")
MODEL_VARIANTS = ("weather_attention_m0", "weather_attention_calendar_m1")
RHO_EXPERIMENT_ROLES = ("primary", "fixed_grid_sensitivity")
RHO_FIXED_GRID = (0.8, 1.1, 1.4, 1.62, 1.9, 2.2, 2.7)
HISTORY_WEEKS_ALLOWED = (2, 4, 6)


class HongKongReconstructionRunError(RuntimeError):
    """Raised when a run would violate the locked reconstruction protocol."""


@dataclass(frozen=True)
class HongKongReconstructionRunConfig:
    trajectory: str = "pre_2020"
    representation: str = "weekly_mean"
    history_weeks: int = 4
    history_common_support_weeks: int = 4
    epochs: int = 1500
    segment_weeks: int = 26
    seed: int = 0
    learning_rate: float = 1.0e-3
    hidden_dim: int = 64
    num_heads: int = 1
    attention_dropout: float = 0.0
    model_variant: str = "weather_attention_m0"
    calendar_harmonic_1_max_logit_amplitude: float = 0.45
    calendar_harmonic_2_max_logit_amplitude: float = 0.25
    continuity_weight: float = 1.0
    beta_smoothness_weight: float = 0.0
    patience: int | None = 350
    rho: float = 1.62
    rho_experiment_role: str = "primary"
    gamma: float = 1.0 / 3.0
    omega: float = 1.0 / 180.0
    dynamics_variant: str = "independent_sirs"
    competition_kappa: float = 0.0
    progress_every: int = 100
    device: str = "cuda"
    overwrite: bool = False

    def validate(self) -> "HongKongReconstructionRunConfig":
        if self.trajectory not in TRAJECTORIES:
            raise HongKongReconstructionRunError(
                f"trajectory must be one of {tuple(TRAJECTORIES)}, got {self.trajectory!r}"
            )
        if self.representation not in REPRESENTATIONS:
            raise HongKongReconstructionRunError(
                f"representation must be one of {REPRESENTATIONS}; hierarchical_daily is intentionally not flattened into this weekly attention runner"
            )
        if self.model_variant not in MODEL_VARIANTS:
            raise HongKongReconstructionRunError(f"model_variant must be one of {MODEL_VARIANTS}")
        if self.history_weeks not in HISTORY_WEEKS_ALLOWED:
            raise HongKongReconstructionRunError(
                f"history_weeks must be one of {HISTORY_WEEKS_ALLOWED}"
            )
        if self.history_common_support_weeks not in HISTORY_WEEKS_ALLOWED:
            raise HongKongReconstructionRunError(
                f"history_common_support_weeks must be one of {HISTORY_WEEKS_ALLOWED}"
            )
        if self.history_common_support_weeks < self.history_weeks:
            raise HongKongReconstructionRunError(
                "history_common_support_weeks must be at least history_weeks"
            )
        if (self.history_weeks, self.history_common_support_weeks) != (4, 4) and self.representation != "weekly_mean":
            raise HongKongReconstructionRunError(
                "variable-history sensitivity is defined only for weekly_mean inputs"
            )
        for name in ("calendar_harmonic_1_max_logit_amplitude", "calendar_harmonic_2_max_logit_amplitude"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not np.isfinite(float(value)) or float(value) <= 0.0:
                raise HongKongReconstructionRunError(f"{name} must be a finite positive scalar")
        if self.device != "cuda":
            raise HongKongReconstructionRunError("this formal runner requires device='cuda'; CPU fallback is forbidden")
        if self.overwrite:
            raise HongKongReconstructionRunError(
                "--overwrite is intentionally disabled: version output paths are immutable; choose a new versioned output directory"
            )
        if not isinstance(self.epochs, int) or self.epochs <= 0:
            raise HongKongReconstructionRunError("epochs must be a positive integer")
        if not isinstance(self.segment_weeks, int) or self.segment_weeks <= 0:
            raise HongKongReconstructionRunError("segment_weeks must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise HongKongReconstructionRunError("seed must be a non-negative integer")
        if not isinstance(self.progress_every, int) or self.progress_every <= 0:
            raise HongKongReconstructionRunError("progress_every must be a positive integer")
        if self.hidden_dim <= 0 or self.num_heads <= 0 or self.hidden_dim % self.num_heads:
            raise HongKongReconstructionRunError("hidden_dim must be positive and divisible by num_heads")
        if not isinstance(self.gamma, (int, float)) or not np.isfinite(float(self.gamma)) or float(self.gamma) <= 0.0:
            raise HongKongReconstructionRunError("gamma must be a finite positive per-day rate")
        if not isinstance(self.omega, (int, float)) or not np.isfinite(float(self.omega)) or float(self.omega) < 0.0:
            raise HongKongReconstructionRunError("omega must be a finite non-negative per-day rate")
        if self.dynamics_variant not in {"independent_sirs", "shared_heterologous_competition"}:
            raise HongKongReconstructionRunError(
                "dynamics_variant must be independent_sirs or shared_heterologous_competition"
            )
        if not isinstance(self.competition_kappa, (int, float)) or not np.isfinite(float(self.competition_kappa)):
            raise HongKongReconstructionRunError("competition_kappa must be a finite non-negative per-day rate")
        if not 0.0 <= float(self.competition_kappa) <= 1.0:
            raise HongKongReconstructionRunError(
                "competition_kappa must lie in [0, 1] per day under the M2 comparator contract"
            )
        if self.dynamics_variant == "independent_sirs" and float(self.competition_kappa) != 0.0:
            raise HongKongReconstructionRunError("independent_sirs requires competition_kappa=0")
        if self.dynamics_variant == "shared_heterologous_competition" and float(self.competition_kappa) <= 0.0:
            raise HongKongReconstructionRunError(
                "shared_heterologous_competition requires competition_kappa>0"
            )
        if self.rho_experiment_role not in RHO_EXPERIMENT_ROLES:
            raise HongKongReconstructionRunError(
                f"rho_experiment_role must be one of {RHO_EXPERIMENT_ROLES}"
            )
        if self.rho_experiment_role == "primary":
            if not math.isclose(float(self.rho), 1.62, rel_tol=0.0, abs_tol=1e-12):
                raise HongKongReconstructionRunError(
                    "primary reconstruction locks rho=1.62; use the separately versioned fixed_grid_sensitivity role"
                )
        else:
            if not any(math.isclose(float(self.rho), value, rel_tol=0.0, abs_tol=1e-12) for value in RHO_FIXED_GRID):
                raise HongKongReconstructionRunError(
                    f"fixed-grid rho must be one of {RHO_FIXED_GRID}"
                )
        return self


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert torch/numpy containers to strict JSON primitives for artifacts."""
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _atomic_torch_save(value: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(value), temporary)
    temporary.replace(path)


def _select_trajectory(bundle: ABCRepresentationBundle, trajectory: str) -> ABCTrajectoryInputs:
    wanted = TRAJECTORIES[trajectory]
    matches = [item for item in bundle.trajectories if item.trajectory_id == wanted]
    if len(matches) != 1:
        raise HongKongReconstructionRunError(
            f"expected exactly one independent trajectory {wanted!r}, found {len(matches)}"
        )
    item = matches[0]
    if trajectory == "pre_2020" and item.role != "train":
        raise HongKongReconstructionRunError("pre_2020 is not the canonical 2014--2019 trajectory")
    if trajectory == "post_2022" and item.role != "validation":
        raise HongKongReconstructionRunError("post_2022 is not the canonical 2023--2025 trajectory")
    return item


def _code_file_paths() -> dict[str, Path]:
    """Return the exact local source files required to replay one run.

    The runner writes immutable byte-for-byte copies of these files into every
    newly created output directory.  A run can therefore be checked against
    its own source snapshot even after the working tree changes.
    """
    root = Path(__file__).resolve().parents[1]
    return {
        "runner": Path(__file__).resolve(),
        "reconstruction_trainer": root / "training" / "multiple_shooting_reconstruction.py",
        "multiple_shooting_aux": root / "training" / "multiple_shooting_aux.py",
        "hard_rk4": root / "models" / "hard_rk4.py",
        "networks": root / "models" / "networks.py",
    }


def _code_file_hashes() -> dict[str, str]:
    return {name: _file_sha256(path) for name, path in _code_file_paths().items()}


def _write_code_snapshot(directory: Path, expected_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Copy run-critical source bytes and write a non-circular snapshot manifest.

    The manifest deliberately records only source-file entries.  Its own hash
    is included later in the run success inventory, avoiding a self-referential
    checksum while still binding the full snapshot to the completed run.
    """
    package_root = Path(__file__).resolve().parents[2]
    snapshot_root = directory / "source_snapshot"
    snapshot_root.mkdir(parents=False, exist_ok=False)
    files: dict[str, dict[str, Any]] = {}
    for component, source in _code_file_paths().items():
        source_hash = _file_sha256(source)
        expected = str(expected_hashes.get(component, ""))
        if source_hash != expected:
            raise HongKongReconstructionRunError(
                f"source changed after run plan preparation for {component}: {source_hash} != {expected}"
            )
        relative = source.resolve().relative_to(package_root).as_posix()
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        destination.write_bytes(payload)
        copied_hash = _file_sha256(destination)
        if copied_hash != source_hash:
            raise HongKongReconstructionRunError(f"source snapshot checksum mismatch for {component}")
        files[component] = {
            "relative_path": f"source_snapshot/{relative}",
            "sha256": copied_hash,
            "size_bytes": len(payload),
        }
    manifest = {
        "schema": "hong_kong_multiple_shooting_source_snapshot/v1",
        "snapshot_role": "byte_for_byte_run_critical_source_snapshot",
        "files": files,
    }
    _write_json(directory / "source_snapshot_manifest.json", manifest)
    return manifest


def _source_file_hashes(dataset_dir: Path) -> dict[str, str]:
    # Provenance only.  The official loader has already validated the bound
    # files; this makes their exact bytes conveniently visible in the run config.
    return {
        path.name: _file_sha256(path)
        for path in sorted(dataset_dir.iterdir())
        if path.is_file() and path.name != "hard_rk4_interface_certification_raw_primary_v2.json"
    }


def _history_weekly_mean_inputs(
    root: Path,
    bundle: ABCRepresentationBundle,
    item: ABCTrajectoryInputs,
    *,
    history_weeks: int,
    common_support_weeks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], tuple[int, ...], dict[str, Any]]:
    """Construct R2/R4/R6 weekly-mean inputs on one locked common support.

    Each lag token is the arithmetic mean of the seven daily environmental
    variables over the corresponding antecedent Sunday--Saturday week.  The
    train-fitted lag-token scaler stored in the immutable dataset manifest is
    reused without refitting.  Outcome labels are used only after input windows
    have been dated and remain the original unsmoothed weekly targets.
    """
    manifest_path = root / "dataset_manifest_daily_multiscale_v2.json"
    daily_path = root / "daily_environment_daily_multiscale_v2.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        scaler = manifest["parameters"]["scalers"]["lag_week_summary_features"]
        scaler_params = scaler["parameters"]
    except (KeyError, TypeError) as exc:
        raise HongKongReconstructionRunError(
            "dataset manifest lacks the locked lag-week summary scaler"
        ) from exc
    if scaler.get("fit_segment") != "hk_2014_2019":
        raise HongKongReconstructionRunError("history sensitivity requires the train-fitted HK 2014--2019 scaler")

    variable_by_feature = {
        "Temp_mean": "Temp", "AH_mean": "AH", "SO2_mean": "SO2",
        "NO2_mean": "NO2", "RSP_mean": "RSP", "O3_mean": "O3",
        "UV_Index_mean": "UV_Index",
    }
    expected_features = tuple(variable_by_feature)
    if tuple(MEAN_FEATURES) != expected_features:
        raise HongKongReconstructionRunError("weekly-mean feature order drifted from the audited history builder")
    required_columns = ["Date", "trajectory_id", *variable_by_feature.values()]
    daily = pd.read_csv(daily_path, usecols=required_columns)
    daily["Date"] = pd.to_datetime(daily["Date"], errors="raise")
    daily = daily.loc[daily["trajectory_id"] == item.trajectory_id].copy()
    if daily.empty or daily["Date"].duplicated().any():
        raise HongKongReconstructionRunError("daily history source is empty or has duplicate dates")
    daily = daily.set_index("Date").sort_index()

    target_dates = np.asarray(item.dates, dtype="datetime64[D]")
    target = np.asarray(item.incidence, dtype=np.float64)
    earliest_daily = np.datetime64(daily.index.min().date(), "D")
    # For outcome Saturday D, lag k spans D-(7k+6) through D-7k.
    support_mask = target_dates - np.timedelta64(7 * common_support_weeks + 6, "D") >= earliest_daily
    dates = target_dates[support_mask]
    target = target[support_mask]
    if dates.size == 0:
        raise HongKongReconstructionRunError("common history support is empty")

    lag_order = tuple(range(history_weeks, 0, -1))
    environment = np.empty((dates.size, history_weeks, len(MEAN_FEATURES)), dtype=np.float64)
    for ti, outcome_date in enumerate(dates):
        outcome_ts = pd.Timestamp(str(outcome_date))
        for li, lag in enumerate(lag_order):
            week_end = outcome_ts - pd.Timedelta(days=7 * lag)
            week_start = week_end - pd.Timedelta(days=6)
            block = daily.loc[week_start:week_end, list(variable_by_feature.values())]
            expected_index = pd.date_range(week_start, week_end, freq="D")
            if len(block) != 7 or not block.index.equals(expected_index) or not np.isfinite(block.to_numpy(float)).all():
                raise HongKongReconstructionRunError(
                    f"incomplete/non-finite lag week {lag} for outcome {outcome_ts.date()}"
                )
            raw = block.mean(axis=0)
            for fi, feature in enumerate(MEAN_FEATURES):
                params = scaler_params.get(feature)
                if not isinstance(params, dict) or not np.isfinite(params.get("mean", np.nan)) or not float(params.get("std", 0.0)) > 0.0:
                    raise HongKongReconstructionRunError(f"invalid locked scaler parameters for {feature}")
                environment[ti, li, fi] = (float(raw[variable_by_feature[feature]]) - float(params["mean"])) / float(params["std"])

    # R4 must exactly reproduce the canonical weekly_mean representation on all
    # common dates; this fail-closed check catches date or scaler drift.
    if history_weeks == 4:
        base_by_date = {str(date): values for date, values in zip(item.dates.astype(str), item.weekly_mean_z)}
        reference = np.stack([base_by_date[str(date)] for date in dates.astype(str)])
        max_abs = float(np.max(np.abs(environment - reference)))
        if max_abs > 1.0e-12:
            raise HongKongReconstructionRunError(
                f"reconstructed R4 input differs from canonical weekly_mean_z (max_abs={max_abs:.3g})"
            )
    else:
        max_abs = None

    base_contract = dict(bundle.contracts["weekly_mean"])
    contract: dict[str, Any] = {
        "schema": "hk_history_weekly_mean_representation/v1",
        "representation": "weekly_mean",
        "input_shape": ["T", history_weeks, len(MEAN_FEATURES)],
        "feature_order": list(MEAN_FEATURES),
        "lag_order": list(lag_order),
        "dataset_identity_sha256": bundle.dataset_identity_sha256,
        "source_loader_contract_sha256": base_contract["contract_sha256"],
        "derivation": "seven-day means from canonical daily environment, then locked lag-token z-scaling",
        "common_support_max_lag_weeks": common_support_weeks,
        "outcome_start": np.datetime_as_string(dates[0], unit="D"),
        "outcome_end": np.datetime_as_string(dates[-1], unit="D"),
        "target_transform": "none",
        "scaler_fit_segment": scaler["fit_segment"],
        "scaler_fit_token_count": scaler.get("fit_token_count"),
        "r4_equivalence_max_abs": max_abs,
    }
    contract["contract_sha256"] = _sha256_bytes(_canonical(contract).encode("utf-8"))
    audit = {
        "schema": "hk_history_window_sensitivity_contract/v1",
        "history_weeks": history_weeks,
        "common_support_weeks": common_support_weeks,
        "n_weeks": int(dates.size),
        "outcome_start": np.datetime_as_string(dates[0], unit="D"),
        "outcome_end": np.datetime_as_string(dates[-1], unit="D"),
        "daily_source": daily_path.name,
        "manifest_source": manifest_path.name,
        "lag_definition": "lag k = outcome_date-(7k+6) days through outcome_date-7k days inclusive",
        "interpretation": "input-history sensitivity on common support; not a biological delay estimate or model-selection rule",
    }
    return environment, target, dates, contract, lag_order, audit


def prepare_reconstruction_run(
    dataset_dir: str | Path,
    config: HongKongReconstructionRunConfig,
) -> dict[str, Any]:
    """Load one validated trajectory and construct an audit-ready execution plan.

    This function performs no optimization and does not require CUDA, which makes
    it usable in unit tests and before a formal execution is launched.
    """
    cfg = config.validate()
    root = Path(dataset_dir).resolve(strict=True)
    bundle = load_abc_representations(root)
    item = _select_trajectory(bundle, cfg.trajectory)
    history_audit = None
    if (cfg.history_weeks, cfg.history_common_support_weeks) == (4, 4):
        environment = np.asarray(item.representation(cfg.representation), dtype=np.float64)
        target = np.asarray(item.incidence, dtype=np.float64)
        dates = np.asarray(item.dates, dtype="datetime64[D]")
        contract = dict(bundle.contracts[cfg.representation])
        lag_order = tuple(bundle.lag_order)
    else:
        environment, target, dates, contract, lag_order, history_audit = _history_weekly_mean_inputs(
            root, bundle, item, history_weeks=cfg.history_weeks,
            common_support_weeks=cfg.history_common_support_weeks,
        )
    if environment.ndim != 3 or target.shape != (len(dates), 3) or environment.shape[0] != len(dates):
        raise HongKongReconstructionRunError("selected representation/target has an incompatible reconstruction shape")
    if not np.isfinite(environment).all() or not np.isfinite(target).all() or (target < 0).any():
        raise HongKongReconstructionRunError("validated reconstruction inputs must be finite and non-negative")
    if contract["dataset_identity_sha256"] != bundle.dataset_identity_sha256:
        raise HongKongReconstructionRunError("representation contract dataset identity mismatch")
    return {
        "schema": RUNNER_SCHEMA,
        "estimand": ESTIMAND,
        "forecast_claim_authorized": False,
        "no_policy_gap_bridge": True,
        "dataset_dir": str(root),
        "dataset_identity_sha256": bundle.dataset_identity_sha256,
        "representation_contract": dict(contract),
        "trajectory": {
            "requested": cfg.trajectory,
            "trajectory_id": item.trajectory_id,
            "segment_id": item.segment_id,
            "role": item.role,
            "n_weeks": int(len(dates)),
            "outcome_start": np.datetime_as_string(dates[0], unit="D"),
            "outcome_end": np.datetime_as_string(dates[-1], unit="D"),
        },
        "input_shape": list(environment.shape),
        "incidence_summary": {
            strain: {"min": float(target[:, i].min()), "max": float(target[:, i].max()), "mean": float(target[:, i].mean())}
            for i, strain in enumerate(STRAINS)
        },
        "source_file_sha256": _source_file_hashes(root),
        "code_file_sha256": _code_file_hashes(),
        "environment_sha256": _sha256_bytes(np.ascontiguousarray(environment).tobytes()),
        "target_sha256": _sha256_bytes(np.ascontiguousarray(target).tobytes()),
        "lag_order": list(lag_order),
        "history_sensitivity_contract": history_audit,
        "calendar_basis_contract": {
            "basis": "annual_sin_cos_harmonics_1_and_2_from_observation_dates",
            "shape": [int(len(dates)), 4],
            "sha256": _sha256_bytes(np.ascontiguousarray(_annual_calendar_basis(dates)).tobytes()),
            "outcome_derived": False,
        },
        # Private execution payload; omitted from every persisted JSON document.
        "_environment": environment.tolist(),
        "_target": target.tolist(),
        "_dates": dates.astype("datetime64[D]").astype(str).tolist(),
        "_calendar_basis": _annual_calendar_basis(dates).tolist(),
    }


def _annual_calendar_basis(dates: np.ndarray) -> np.ndarray:
    """Return a fixed annual sin/cos basis (two harmonics) from weekly dates.

    This deterministic date-only basis is deliberately separate from weather
    features and has no outcome-derived tuning.  Its four columns are
    ``sin(annual), cos(annual), sin(semiannual), cos(semiannual)``.
    """
    normalized = np.asarray(dates, dtype="datetime64[D]")
    if normalized.ndim != 1 or normalized.size < 2:
        raise HongKongReconstructionRunError("calendar basis requires at least two weekly dates")
    day_numbers = normalized.astype("int64").astype(np.float64)
    phase = 2.0 * np.pi * day_numbers / 365.2425
    basis = np.column_stack((np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase)))
    if not np.isfinite(basis).all():
        raise HongKongReconstructionRunError("calendar basis contains non-finite values")
    return basis.astype(np.float64, copy=False)


def _build_beta_model(plan: Mapping[str, Any], config: HongKongReconstructionRunConfig) -> torch.nn.Module:
    common = {
        "input_dim": int(plan["input_shape"][-1]),
        "hidden_dim": config.hidden_dim,
        "seq_len": int(plan["input_shape"][-2]),
        "num_heads": config.num_heads,
        "attention_dropout": config.attention_dropout,
    }
    if config.model_variant == "weather_attention_m0":
        return IndependentStrainRawLogitBetaNet(**common)
    if config.model_variant == "weather_attention_calendar_m1":
        return IndependentStrainCalendarRawLogitBetaNet(
            **common,
            calendar_basis=torch.as_tensor(plan["_calendar_basis"], dtype=torch.float64),
            calendar_harmonic_amplitudes=(
                config.calendar_harmonic_1_max_logit_amplitude,
                config.calendar_harmonic_2_max_logit_amplitude,
            ),
        )
    raise HongKongReconstructionRunError(f"unimplemented model variant: {config.model_variant}")


def _require_cuda() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise HongKongReconstructionRunError("CUDA is required for the formal reconstruction but is unavailable; refusing a silent CPU fallback")
    return {
        "device": "cuda:0",
        "name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "dtype": "float64",
    }


def _initial_state_from_first_observation(target: np.ndarray, *, rho: float, gamma: float) -> np.ndarray:
    """Create a documented, first-week-only feasible start; it remains learnable.

    The initialization uses the same fixed ``rho`` and ``gamma`` as the run's
    point-prevalence observation operator.  This avoids silently retaining the
    primary gamma value when a sensitivity retrain changes the infectious period.
    """
    prevalence = np.clip(target[0] / (rho * gamma * 7.0), 1.0e-7, 0.05)
    recovered = np.clip(2.0 * prevalence, 1.0e-7, 0.10)
    susceptible = 1.0 - prevalence - recovered
    if np.any(susceptible <= 0.0):  # defensive; should be impossible under caps.
        raise HongKongReconstructionRunError("first-week initial-state construction was infeasible")
    return np.concatenate((susceptible, prevalence, recovered)).astype(np.float64)


def _r2(observed: np.ndarray, fitted: np.ndarray) -> float | None:
    denominator = float(np.square(observed - observed.mean()).sum())
    if denominator <= np.finfo(np.float64).eps:
        return None
    return float(1.0 - np.square(observed - fitted).sum() / denominator)


def _metrics(observed: np.ndarray, fitted: np.ndarray, result: MultipleShootingReconstructionResult) -> dict[str, Any]:
    by_strain: dict[str, Any] = {}
    for i, strain in enumerate(STRAINS):
        residual = fitted[:, i] - observed[:, i]
        by_strain[strain] = {
            "rmse": float(np.sqrt(np.square(residual).mean())),
            "mae": float(np.abs(residual).mean()),
            "r2": _r2(observed[:, i], fitted[:, i]),
            "observed_min": float(observed[:, i].min()),
            "observed_max": float(observed[:, i].max()),
        }
    return {
        "schema": "hong_kong_multiple_shooting_reconstruction_metrics/v1",
        "estimand": ESTIMAND,
        "forecast_claim_authorized": False,
        "formal_target": "raw_weekly_incidence_population_proportion",
        "checkpoint_selection": "best_reconstruction_loss",
        "best_epoch": result.best_epoch,
        "last_epoch": result.last_epoch,
        "best_variance_normalized_reconstruction_loss": result.best_metric,
        "per_strain": by_strain,
        "reconstruction_physics": dict(result.reconstruction_physics),
        "reconstruction_physics_gate": dict(result.contract["segmented_reconstruction_physics_gate"]),
        "single_shooting_reconstruction_loss": float(result.single_shooting["loss"]),
        "single_shooting_physics_gate": dict(result.single_shooting["physics_gate"]),
        "continuity_loss_weighted": float(result.continuity_loss.item()),
        "continuity_loss_unweighted": float(result.unweighted_continuity_loss.item()),
        "per_boundary_continuity_loss": result.per_boundary_continuity_loss.numpy().astype(float).tolist(),
        "beta_parameterization": {
            "beta_output_contract": result.contract["beta_output_contract"],
            "beta_network_output_semantics": result.contract["beta_network_output_semantics"],
        },
    }


def _beta_parameterization_metadata(model: torch.nn.Module) -> dict[str, Any]:
    initializers = getattr(model, "beta_initializers_per_day", None)
    if initializers is None:
        initializers_document = None
    else:
        initializers_document = {
            strain: float(value) for strain, value in zip(STRAINS, initializers)
        }
    metadata = {
        "beta_model_class": type(model).__name__,
        "beta_output_contract": BETA_OUTPUT_CONTRACT_RAW_LOGIT,
        "beta_output_semantics": getattr(model, "beta_output_semantics", None),
        "beta_positivity_transform": "softplus_plus_epsilon_once",
        "beta_initializers_per_day": initializers_document,
    }
    calendar_metadata = getattr(model, "calendar_metadata", None)
    if callable(calendar_metadata):
        metadata["calendar_baseline"] = calendar_metadata()
    return metadata


def _checkpoint_payload(
    *, plan: Mapping[str, Any], config: HongKongReconstructionRunConfig,
    model: torch.nn.Module, initial_logits: torch.Tensor,
    internal_logits: torch.Tensor, epoch: int, best_metric: float,
) -> dict[str, Any]:
    initial_state = bounded_segment_states(initial_logits.unsqueeze(0), 1.0e-8).squeeze(0).detach().cpu()
    return {
        "schema": "hong_kong_multiple_shooting_checkpoint/v2",
        "estimand": ESTIMAND,
        "forecast_claim_authorized": False,
        "selected_epoch": int(epoch),
        "selected_reconstruction_loss": float(best_metric),
        "model_class": type(model).__name__,
        "beta_parameterization": _beta_parameterization_metadata(model),
        "model_kwargs": {
            "input_dim": int(plan["input_shape"][-1]), "hidden_dim": config.hidden_dim,
            "seq_len": int(plan["input_shape"][-2]), "num_heads": config.num_heads,
            "attention_dropout": config.attention_dropout,
            **({
                "calendar_basis": model.calendar_basis.detach().cpu().clone(),
                "calendar_harmonic_amplitudes": model.calendar_harmonic_amplitudes.detach().cpu().clone(),
            } if hasattr(model, "calendar_basis") else {}),
        },
        "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "initial_state": initial_state,
        "initial_state_logits": initial_logits.detach().cpu().clone(),
        "internal_segment_state_logits": internal_logits.detach().cpu().clone(),
        "rho_fixed": config.rho,
        "dataset_identity_sha256": plan["dataset_identity_sha256"],
        "representation_contract_sha256": plan["representation_contract"]["contract_sha256"],
        "trajectory_id": plan["trajectory"]["trajectory_id"],
        "no_policy_gap_bridge": True,
    }


def _write_trajectory(path: Path, plan: Mapping[str, Any], result: MultipleShootingReconstructionResult, segment_weeks: int) -> None:
    trajectory = plan["trajectory"]
    dates = np.arange(0)  # keep explicit date conversion below and avoid an implicit model timeline.
    del dates
    item_dates = np.asarray(plan["_dates"], dtype="datetime64[D]")
    observed = np.asarray(plan["_target"], dtype=np.float64)
    fitted = result.incidence.numpy()
    betas = result.betas.numpy()
    states = result.states.numpy()
    fields = ["date", "trajectory_id", "segment_id"]
    fields += [f"observed_{strain}" for strain in STRAINS]
    fields += [f"fitted_{strain}" for strain in STRAINS]
    fields += [f"beta_{strain}" for strain in STRAINS]
    fields += [f"S_{strain}" for strain in STRAINS] + [f"I_{strain}" for strain in STRAINS] + [f"R_{strain}" for strain in STRAINS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for week in range(len(item_dates)):
            row: dict[str, Any] = {
                "date": np.datetime_as_string(item_dates[week], unit="D"),
                "trajectory_id": trajectory["trajectory_id"],
                "segment_id": week // segment_weeks,
            }
            for index, strain in enumerate(STRAINS):
                row[f"observed_{strain}"] = float(observed[week, index])
                row[f"fitted_{strain}"] = float(fitted[week, index])
                row[f"beta_{strain}"] = float(betas[week, index])
                row[f"S_{strain}"] = float(states[week, index])
                row[f"I_{strain}"] = float(states[week, 3 + index])
                row[f"R_{strain}"] = float(states[week, 6 + index])
            writer.writerow(row)


def _write_beta_attention(directory: Path, plan: Mapping[str, Any], result: MultipleShootingReconstructionResult) -> None:
    """Persist physical beta, its actual raw-logit precursor eta, and lag weights.

    The formal M1/M2 networks emit raw transmission logits, with the trainer
    applying exactly one ``softplus`` to obtain positive physical beta. Saving
    both arrays prevents downstream SHAP/PySR code from silently treating beta
    itself as the neural-network output or reconstructing a different link.
    """
    dates = np.asarray(plan["_dates"], dtype="datetime64[D]")
    attention = result.attention.numpy()
    expected_attention_shape = (len(dates), 3, len(plan["lag_order"]))
    if attention.shape != expected_attention_shape:
        raise HongKongReconstructionRunError(
            f"independent-strain weekly attention must have shape {expected_attention_shape}, got {attention.shape}"
        )
    parameters = list(result.model.parameters())
    if not parameters:
        raise HongKongReconstructionRunError("beta network has no parameters; cannot replay raw eta")
    parameter = parameters[0]
    environment = torch.as_tensor(plan["_environment"], dtype=parameter.dtype, device=parameter.device)
    was_training = result.model.training
    result.model.eval()
    with torch.no_grad():
        eta, replay_attention = result.model(environment)
    result.model.train(was_training)
    if eta.shape != result.betas.shape:
        raise HongKongReconstructionRunError(
            f"raw eta replay must have beta shape {tuple(result.betas.shape)}, got {tuple(eta.shape)}"
        )
    if replay_attention.shape != result.attention.shape:
        raise HongKongReconstructionRunError("raw eta replay attention shape differs from selected reconstruction")
    eps = torch.finfo(eta.dtype).eps
    beta_from_eta = torch.nn.functional.softplus(eta) + eps
    if not torch.allclose(beta_from_eta.detach().cpu(), result.betas, rtol=0.0, atol=1.0e-11):
        raise HongKongReconstructionRunError(
            "saved raw eta does not reproduce selected physical beta under the declared single softplus link"
        )
    eta_np = eta.detach().cpu().numpy()
    np.savez_compressed(
        directory / "beta_attention.npz", dates=dates.astype("datetime64[D]").astype(str),
        eta=eta_np, beta=result.betas.numpy(), attention=attention,
        lag_week_order=np.asarray(plan["lag_order"], dtype=np.int64),
        beta_link=np.asarray("beta = softplus(eta) + machine_epsilon"),
    )
    fields = ["date", "strain", "eta", "beta"] + [
        f"attention_lag_week_{lag}" for lag in plan["lag_order"]
    ]
    with (directory / "beta_attention.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for week, date in enumerate(dates):
            for index, strain in enumerate(STRAINS):
                row = {
                    "date": np.datetime_as_string(date, unit="D"),
                    "strain": strain,
                    "eta": float(eta_np[week, index]),
                    "beta": float(result.betas[week, index]),
                }
                row.update({f"attention_lag_week_{lag}": float(attention[week, index, pos]) for pos, lag in enumerate(plan["lag_order"])})
                writer.writerow(row)


def _write_single_shooting_diagnostic(
    directory: Path, plan: Mapping[str, Any], result: MultipleShootingReconstructionResult
) -> str:
    """Persist global single-shooting arrays separately from JSON diagnostics."""
    diagnostic = result.single_shooting
    required = {"incidence", "states", "terminal_state", "physics", "physics_gate", "loss", "per_strain_loss"}
    missing = sorted(required.difference(diagnostic))
    if missing:
        raise HongKongReconstructionRunError(f"single-shooting diagnostic missing fields: {missing}")
    npz_name = "single_shooting_diagnostic.npz"
    npz_path = directory / npz_name
    np.savez_compressed(
        npz_path,
        dates=np.asarray(plan["_dates"], dtype=str),
        observed_incidence=np.asarray(plan["_target"], dtype=np.float64),
        fitted_incidence=diagnostic["incidence"].detach().cpu().numpy(),
        states=diagnostic["states"].detach().cpu().numpy(),
        terminal_state=diagnostic["terminal_state"].detach().cpu().numpy(),
        beta=result.betas.numpy(),
    )
    public = {
        "schema": "hong_kong_multiple_shooting_single_shooting_diagnostic/v2",
        "evaluation_mode": diagnostic["evaluation_mode"],
        "contract_checked": bool(diagnostic["contract_checked"]),
        "interpretation": diagnostic["interpretation"],
        "loss": float(diagnostic["loss"]),
        "per_strain_loss": [float(value) for value in diagnostic["per_strain_loss"]],
        "physics": {key: float(value) for key, value in diagnostic["physics"].items()},
        "physics_gate": dict(diagnostic["physics_gate"]),
        "arrays": {
            "file": npz_name,
            "sha256": _file_sha256(npz_path),
            "shapes": {
                "observed_incidence": list(np.asarray(plan["_target"]).shape),
                "fitted_incidence": list(diagnostic["incidence"].shape),
                "states": list(diagnostic["states"].shape),
                "terminal_state": list(diagnostic["terminal_state"].shape),
                "beta": list(result.betas.shape),
            },
        },
    }
    _write_json(directory / "single_shooting_diagnostic.json", public)
    return npz_name


def _write_interpretation_handoff(
    directory: Path, plan: Mapping[str, Any], metrics: Mapping[str, Any],
    single_shooting_npz: str,
) -> None:
    """Write an explicit, non-causal beta/SHAP/PySR analysis handoff contract."""
    required_files = [
        "checkpoint.pt", "trajectory.csv", "beta_attention.npz", "beta_attention.csv",
        "single_shooting_diagnostic.json", single_shooting_npz, "reconstruction_metrics.json",
    ]
    handoff = {
        "schema": "hong_kong_multiple_shooting_interpretation_handoff/v1",
        "estimand": ESTIMAND,
        "forecast_claim_authorized": False,
        "causal_claim_authorized": False,
        "trajectory_id": plan["trajectory"]["trajectory_id"],
        "dataset_identity_sha256": plan["dataset_identity_sha256"],
        "representation_contract_sha256": plan["representation_contract"]["contract_sha256"],
        "code_file_sha256": dict(plan["code_file_sha256"]),
        "physics_gate": {
            "segmented_reconstruction": dict(metrics["reconstruction_physics_gate"]),
            "full_single_shooting": dict(metrics["single_shooting_physics_gate"]),
        },
        "artifacts": _artifact_inventory(directory, required_files),
        "beta_analysis": {
            "input": "beta_attention.npz",
            "date_index": "dates",
            "eta_array": "eta",
            "beta_array": "beta",
            "beta_link": "beta = softplus(eta) + machine_epsilon",
            "attention_array": "attention",
            "allowed_interpretation": "model-derived latent transmission-rate reconstruction; report descriptive uncertainty and do not call causal",
        },
        "shap_analysis": {
            "checkpoint": "checkpoint.pt",
            "environment_source": "representation contract and dataset identity above",
            "target_use": "no incidence labels are inputs to SHAP attribution",
            "allowed_interpretation": "feature attribution for the fitted beta network only; not a causal effect estimate",
        },
        "pysr_analysis": {
            "response": "raw eta from beta_attention.npz field eta; physical beta = softplus(eta) + machine_epsilon",
            "predictors": "weather lag representation defined by representation contract",
            "forbidden_inputs": ["future incidence", "holdout incidence", "synthetic beta truth"],
            "allowed_interpretation": "descriptive candidate symbolic approximation to the fitted raw-logit mapping; independently validate before scientific mechanism claims",
        },
    }
    _write_json(directory / "interpretation_handoff.json", handoff)


def _artifact_inventory(directory: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    return {name: {"sha256": _file_sha256(directory / name), "size_bytes": (directory / name).stat().st_size} for name in sorted(names)}


def run_hong_kong_multiple_shooting_reconstruction(
    dataset_dir: str | Path,
    output_dir: str | Path,
    config: HongKongReconstructionRunConfig | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one reconstruction or return a CUDA-verified dry-run plan."""
    cfg = (config or HongKongReconstructionRunConfig()).validate()
    plan = prepare_reconstruction_run(dataset_dir, cfg)
    cuda = _require_cuda()
    public_plan = {key: value for key, value in plan.items() if not key.startswith("_")}
    if dry_run:
        return {"status": "dry_run_validated", "cuda": cuda, "plan": public_plan}

    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise HongKongReconstructionRunError(f"refusing to overwrite existing output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    history_path = output / "history.csv"
    history_fields: list[str] | None = None

    try:
        environment = np.asarray(plan["_environment"], dtype=np.float64)
        target = np.asarray(plan["_target"], dtype=np.float64)
        initial = _initial_state_from_first_observation(target, rho=cfg.rho, gamma=cfg.gamma)
        torch.manual_seed(cfg.seed)
        model = _build_beta_model(plan, cfg)
        train_config = MultipleShootingReconstructionConfig(
            epochs=cfg.epochs, learning_rate=cfg.learning_rate, hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout,
            gamma=cfg.gamma, omega=cfg.omega, dynamics_variant=cfg.dynamics_variant,
            competition_kappa=cfg.competition_kappa, rho=cfg.rho,
            segment_weeks=cfg.segment_weeks, continuity_weight=cfg.continuity_weight,
            beta_smoothness_weight=cfg.beta_smoothness_weight,
            beta_output_contract=BETA_OUTPUT_CONTRACT_RAW_LOGIT, optimization_seed=cfg.seed,
            patience=cfg.patience,
        )
        source_snapshot = _write_code_snapshot(output, plan["code_file_sha256"])
        config_document = {
            "schema": RUNNER_SCHEMA,
            "status": "running",
            "source_snapshot": source_snapshot,
            "started_at_utc": _utc(),
            "runner_config": asdict(cfg),
            "model_variant": cfg.model_variant,
            "cuda": cuda,
            "estimand": ESTIMAND,
            "forecast_claim_authorized": False,
            "rho_fixed": float(cfg.rho),
            "rho_experiment_role": cfg.rho_experiment_role,
            "dynamics_variant": cfg.dynamics_variant,
            "competition_kappa_per_day": float(cfg.competition_kappa),
            "no_policy_gap_bridge": True,
            "initial_state_strategy": "learnable_feasible_state_all_segments_initialized_from_first_observed_week_only_no_boundary_outcomes",
            "beta_parameterization": _beta_parameterization_metadata(model),
            **public_plan,
        }
        _write_json(output / "config.json", config_document)
        _write_json(output / "manifest.json", {
            "schema": "hong_kong_multiple_shooting_manifest/v2", "status": "running",
            "created_at_utc": _utc(), "estimand": ESTIMAND,
            "forecast_claim_authorized": False, "no_policy_gap_bridge": True,
        })

        def on_epoch(event: Mapping[str, Any]) -> None:
            nonlocal history_fields
            row = dict(event["history"])
            if history_fields is None:
                history_fields = list(row)
                with history_path.open("w", newline="", encoding="utf-8") as handle:
                    csv.DictWriter(handle, fieldnames=history_fields).writeheader()
            with history_path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=history_fields).writerow(row)
            if bool(event["is_new_best"]):
                checkpoint = dict(event["checkpoint"])
                _atomic_torch_save(_checkpoint_payload(
                    plan=plan, config=cfg, model=model,
                    initial_logits=checkpoint["initial_logits"], internal_logits=checkpoint["internal_logits"],
                    epoch=int(event["best_epoch"]), best_metric=float(event["best_metric"]),
                ), output / "checkpoint.pt")
            epoch = int(event["epoch"])
            if epoch == 1 or epoch % cfg.progress_every == 0 or epoch == cfg.epochs:
                print(f"[reconstruction] epoch={epoch}/{cfg.epochs} loss={row['loss_reconstruction']:.6g} best={float(event['best_metric']):.6g}", flush=True)

        result = train_multiple_shooting_reconstruction(
            environment, target, initial, beta_net=model, config=train_config,
            device="cuda", verbose=False, epoch_callback=on_epoch,
        )
        # Replace any interim checkpoint with exactly the selected final state.
        _atomic_torch_save(_checkpoint_payload(
            plan=plan, config=cfg, model=result.model,
            initial_logits=result.initial_state_logits.detach(),
            internal_logits=result.internal_state_logits.detach(), epoch=result.best_epoch, best_metric=result.best_metric,
        ), output / "checkpoint.pt")
        _write_trajectory(output / "trajectory.csv", plan, result, cfg.segment_weeks)
        _write_beta_attention(output, plan, result)
        metrics = _metrics(target, result.incidence.numpy(), result)
        _write_json(output / "reconstruction_metrics.json", metrics)
        single_shooting_npz = _write_single_shooting_diagnostic(output, plan, result)
        _write_interpretation_handoff(output, plan, metrics, single_shooting_npz)
        _write_json(output / "manifest.json", {
            "schema": "hong_kong_multiple_shooting_manifest/v2", "status": "completed",
            "completed_at_utc": _utc(), "estimand": ESTIMAND,
            "forecast_claim_authorized": False, "no_policy_gap_bridge": True,
            "dataset_identity_sha256": plan["dataset_identity_sha256"],
            "representation_contract_sha256": plan["representation_contract"]["contract_sha256"],
            "trajectory_id": plan["trajectory"]["trajectory_id"],
        })
        snapshot_names = ["source_snapshot_manifest.json"] + [
            metadata["relative_path"] for metadata in source_snapshot["files"].values()
        ]
        names = ["config.json", "manifest.json", "history.csv", "trajectory.csv", "beta_attention.npz", "beta_attention.csv", "reconstruction_metrics.json", "single_shooting_diagnostic.json", "single_shooting_diagnostic.npz", "interpretation_handoff.json", "checkpoint.pt", *snapshot_names]
        _write_json(output / "_SUCCESS.json", {
            "schema": "hong_kong_multiple_shooting_success/v2", "status": "success",
            "completed_at_utc": _utc(), "success_written_last": True,
            "artifact_inventory": _artifact_inventory(output, names),
        })
        return {"status": "success", "output_dir": str(output), "best_epoch": result.best_epoch, "best_metric": result.best_metric}
    except Exception as exc:
        _write_json(output / "_FAILED.json", {
            "schema": "hong_kong_multiple_shooting_failure/v2", "status": "failed",
            "failed_at_utc": _utc(), "error_type": type(exc).__name__, "error": str(exc),
        })
        raise


def _default_output(config: HongKongReconstructionRunConfig) -> Path:
    representation = "wm" if config.representation == "weekly_mean" else "lrs"
    suffix = "" if config.model_variant == "weather_attention_m0" else "_calendar_m1"
    dynamics_suffix = "" if config.dynamics_variant == "independent_sirs" else f"_m2k{config.competition_kappa:g}"
    history_suffix = "" if (config.history_weeks, config.history_common_support_weeks) == (4, 4) else f"_r{config.history_weeks}cs{config.history_common_support_weeks}"
    return Path("SIRS_PINN_v2/outputs/hong_kong_multiple_shooting_reconstruction") / (
        f"hk_{config.trajectory}_{representation}_ms{config.segment_weeks}_seed{config.seed}_v2{suffix}{dynamics_suffix}{history_suffix}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="Raw_Data_Export/04_Processed_Daily_Multiscale/daily_multiscale_v2")
    parser.add_argument("--output-dir")
    parser.add_argument("--trajectory", choices=tuple(TRAJECTORIES), default="pre_2020")
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="weekly_mean")
    parser.add_argument("--history-weeks", type=int, choices=HISTORY_WEEKS_ALLOWED, default=4)
    parser.add_argument("--history-common-support-weeks", type=int, choices=HISTORY_WEEKS_ALLOWED, default=4)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--segment-weeks", type=int, default=26)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--attention-dropout", type=float, default=0.0)
    parser.add_argument("--model-variant", choices=MODEL_VARIANTS, default="weather_attention_m0")
    parser.add_argument("--calendar-harmonic-1-max-logit-amplitude", type=float, default=0.45)
    parser.add_argument("--calendar-harmonic-2-max-logit-amplitude", type=float, default=0.25)
    parser.add_argument("--continuity-weight", type=float, default=1.0)
    parser.add_argument("--beta-smoothness-weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=350)
    parser.add_argument("--rho", type=float, default=1.62)
    parser.add_argument("--rho-experiment-role", choices=RHO_EXPERIMENT_ROLES, default="primary")
    parser.add_argument("--gamma", type=float, default=1.0 / 3.0, help="fixed recovery rate in day^-1 for this retrain")
    parser.add_argument("--omega", type=float, default=1.0 / 180.0, help="fixed immunity-waning rate in day^-1 for this retrain")
    parser.add_argument("--dynamics-variant", choices=("independent_sirs", "shared_heterologous_competition"), default="independent_sirs")
    parser.add_argument("--competition-kappa", type=float, default=0.0, help="fixed shared heterologous competition/cross-protection rate (day^-1) for M2")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Rejected by design; select a new versioned output directory instead.")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = HongKongReconstructionRunConfig(
        trajectory=args.trajectory, representation=args.representation,
        history_weeks=args.history_weeks, history_common_support_weeks=args.history_common_support_weeks,
        epochs=args.epochs,
        segment_weeks=args.segment_weeks, seed=args.seed, learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim, num_heads=args.num_heads, attention_dropout=args.attention_dropout,
        model_variant=args.model_variant,
        calendar_harmonic_1_max_logit_amplitude=args.calendar_harmonic_1_max_logit_amplitude,
        calendar_harmonic_2_max_logit_amplitude=args.calendar_harmonic_2_max_logit_amplitude,
        continuity_weight=args.continuity_weight, beta_smoothness_weight=args.beta_smoothness_weight,
        patience=args.patience, rho=args.rho, rho_experiment_role=args.rho_experiment_role,
        gamma=args.gamma, omega=args.omega, dynamics_variant=args.dynamics_variant,
        competition_kappa=args.competition_kappa, progress_every=args.progress_every, overwrite=args.overwrite,
    )
    output = Path(args.output_dir) if args.output_dir else _default_output(config)
    result = run_hong_kong_multiple_shooting_reconstruction(
        args.artifact_dir, output, config, dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
