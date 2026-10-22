"""Isolated daily-mechanism synthetic benchmark for A/B/C beta encoders.

This module deliberately does not train a neural network.  It generates one
shared synthetic data contract containing daily windows, weekly-mean and rich
weekly summaries, auditable mechanism truth, and hard-RK4 incidence.  Outcome
week weather is never exposed: each input window contains only days -34..-7
relative to the outcome-week end, ordered as lag weeks [4, 3, 2, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import numpy as np
import torch

from SIRS_PINN_v2.models.hard_rk4 import integrate_sirs, predict_incidence

SCHEMA_VERSION = 1
PIPELINE_VERSION = "daily_attention_synthetic_benchmark_v1"
LAG_WEEK_ORDER = (4, 3, 2, 1)
DAY_OFFSETS = tuple(range(-34, -6))
WEATHER_VARIABLES = ("Temp", "AH", "SO2", "NO2", "RSP", "O3", "UV_Index")
STRAINS = ("H1", "H3", "B")
RICH_SUMMARY_PRESET: Mapping[str, tuple[str, ...]] = {
    "Temp": ("mean", "min", "range"),
    "AH": ("mean", "min", "range"),
    "SO2": ("mean", "max"),
    "NO2": ("mean", "max"),
    "RSP": ("mean", "max"),
    "O3": ("mean", "max"),
    "UV_Index": ("mean", "max"),
}
RICH_FEATURE_NAMES = tuple(
    f"{variable}_{statistic}"
    for variable, statistics in RICH_SUMMARY_PRESET.items()
    for statistic in statistics
)
SCENARIOS = ("S0_null", "S1_weekly_mean", "S2_extreme_day", "S3_persistent_3day", "S4_interaction")
_SCENARIO_ALIASES = {
    "S0": "S0_null",
    "null": "S0_null",
    "S0_null": "S0_null",
    "S1": "S1_weekly_mean",
    "weekly_mean": "S1_weekly_mean",
    "S1_weekly_mean": "S1_weekly_mean",
    "S2": "S2_extreme_day",
    "extreme_day": "S2_extreme_day",
    "S2_extreme_day": "S2_extreme_day",
    "S3": "S3_persistent_3day",
    "persistent_3day": "S3_persistent_3day",
    "S3_persistent_3day": "S3_persistent_3day",
    "S4": "S4_interaction",
    "interaction": "S4_interaction",
    "S4_interaction": "S4_interaction",
}

_ARRAY_KEYS = (
    "daily_weather",
    "weekly_mean",
    "weekly_rich_summary",
    "true_beta",
    "true_mechanism_driver",
    "true_log_beta_effect",
    "true_mechanism_mask",
    "states",
    "terminal_state",
    "weekly_infection_flow",
    "incidence_clean",
    "incidence_observed",
    "observation_noise_multiplier",
    "outcome_end_day_index",
    "window_day_indices",
)


class DailyAttentionBenchmarkError(ValueError):
    """Raised when the synthetic benchmark contract is invalid."""


@dataclass(frozen=True)
class DailyAttentionSyntheticBenchmark:
    """In-memory, hash-bound synthetic benchmark artifact."""

    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class _MechanismEvaluation:
    beta: np.ndarray
    driver: np.ndarray
    log_effect: np.ndarray
    mask: np.ndarray
    specification: Mapping[str, Any]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    header = _canonical_json({"dtype": contiguous.dtype.str, "shape": list(contiguous.shape)})
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _contract_sha256(core_metadata: Mapping[str, Any], hashes: Mapping[str, str]) -> str:
    return hashlib.sha256(
        _canonical_json({"metadata": core_metadata, "array_sha256": hashes})
    ).hexdigest()


def _normalise_scenario(scenario: str) -> str:
    if not isinstance(scenario, str):
        raise TypeError("scenario must be a string")
    try:
        return _SCENARIO_ALIASES[scenario]
    except KeyError as exc:
        raise DailyAttentionBenchmarkError(
            f"unknown scenario {scenario!r}; expected one of {tuple(_SCENARIO_ALIASES)}"
        ) from exc


def _require_plain_int(name: str, value: int, minimum: int = 0) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _require_finite_scalar(name: str, value: float, *, positive: bool = False, nonnegative: bool = False) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a numeric scalar")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _weekly_mean(daily_weather: np.ndarray) -> np.ndarray:
    return np.mean(daily_weather, axis=2, dtype=np.float64)


def _weekly_rich_summary(daily_weather: np.ndarray) -> np.ndarray:
    if daily_weather.ndim != 4 or daily_weather.shape[1:] != (4, 7, 7):
        raise DailyAttentionBenchmarkError(
            f"daily_weather must have shape (T,4,7,7), got {daily_weather.shape}"
        )
    pieces: list[np.ndarray] = []
    variable_index = {name: index for index, name in enumerate(WEATHER_VARIABLES)}
    for variable, statistics in RICH_SUMMARY_PRESET.items():
        values = daily_weather[..., variable_index[variable]]
        for statistic in statistics:
            if statistic == "mean":
                pieces.append(values.mean(axis=2, dtype=np.float64))
            elif statistic == "min":
                pieces.append(values.min(axis=2))
            elif statistic == "max":
                pieces.append(values.max(axis=2))
            elif statistic == "range":
                pieces.append(values.max(axis=2) - values.min(axis=2))
            else:  # pragma: no cover - frozen preset
                raise DailyAttentionBenchmarkError(f"unsupported summary statistic {statistic!r}")
    return np.stack(pieces, axis=-1).astype(np.float64, copy=False)


def _generate_weather_timeline(n_days: int, weather_seed: int) -> np.ndarray:
    """Generate correlated standardized daily weather without outcome data."""

    rng = np.random.Generator(np.random.PCG64(weather_seed))
    innovations = rng.standard_normal((n_days, 4), dtype=np.float64)
    latent = np.zeros_like(innovations)
    latent[0] = innovations[0]
    ar = np.asarray([0.88, 0.78, 0.72, 0.82], dtype=np.float64)
    innovation_scale = np.sqrt(1.0 - ar * ar)
    for day in range(1, n_days):
        latent[day] = ar * latent[day - 1] + innovation_scale * innovations[day]

    day = np.arange(n_days, dtype=np.float64)
    annual = 2.0 * np.pi * day / 365.25
    synoptic = 2.0 * np.pi * day / 21.0
    independent = rng.standard_normal((n_days, 7), dtype=np.float64)
    weather = np.empty((n_days, 7), dtype=np.float64)
    weather[:, 0] = 0.85 * np.sin(annual) + 0.55 * latent[:, 0] + 0.18 * independent[:, 0]
    weather[:, 1] = 0.45 * np.sin(annual - 0.5) + 0.35 * latent[:, 0] + 0.55 * latent[:, 1] + 0.18 * independent[:, 1]
    weather[:, 2] = 0.55 * latent[:, 2] + 0.25 * np.cos(synoptic) + 0.22 * independent[:, 2]
    weather[:, 3] = 0.45 * latent[:, 2] + 0.45 * latent[:, 3] + 0.20 * independent[:, 3]
    weather[:, 4] = 0.35 * latent[:, 1] + 0.55 * latent[:, 3] + 0.22 * independent[:, 4]
    weather[:, 5] = 0.50 * np.sin(annual + 0.8) - 0.30 * latent[:, 2] + 0.25 * independent[:, 5]
    weather[:, 6] = 0.90 * np.sin(annual + 0.2) - 0.20 * latent[:, 1] + 0.20 * independent[:, 6]
    if not np.isfinite(weather).all():  # pragma: no cover - defensive
        raise DailyAttentionBenchmarkError("weather generator produced non-finite values")
    return weather


def _base_beta(n_weeks: int) -> np.ndarray:
    week = np.arange(n_weeks, dtype=np.float64)[:, None]
    base = np.asarray([0.43, 0.40, 0.37], dtype=np.float64)[None, :]
    phase = np.asarray([0.0, 0.8, 1.6], dtype=np.float64)[None, :]
    return base * np.exp(0.075 * np.sin(2.0 * np.pi * week / 52.0 + phase))


def evaluate_true_mechanism(daily_weather: np.ndarray, scenario: str) -> _MechanismEvaluation:
    """Evaluate a frozen truth mechanism on `(T,4,7,7)` weather.

    This public evaluator is useful for controlled perturbation tests.  It has
    no random state and therefore cleanly separates mechanism truth from the
    weather realization and observation noise.
    """

    daily = np.asarray(daily_weather)
    if daily.dtype != np.float64:
        raise DailyAttentionBenchmarkError("daily_weather must have dtype float64")
    if daily.ndim != 4 or daily.shape[1:] != (4, 7, 7) or daily.shape[0] < 1:
        raise DailyAttentionBenchmarkError(
            f"daily_weather must have shape (T,4,7,7) with T>=1, got {daily.shape}"
        )
    if not np.isfinite(daily).all():
        raise DailyAttentionBenchmarkError("daily_weather contains non-finite values")
    scenario = _normalise_scenario(scenario)

    t_count = daily.shape[0]
    driver = np.zeros((t_count, 3), dtype=np.float64)
    mask = np.zeros((t_count, 3, 4, 7, 7), dtype=bool)
    coefficients = np.asarray([0.16, 0.13, 0.10], dtype=np.float64)
    variable_index = {name: index for index, name in enumerate(WEATHER_VARIABLES)}

    if scenario == "S0_null":
        specification: dict[str, Any] = {
            "kind": "null",
            "formula": "log(beta/base_beta)=0",
            "weather_dependence": False,
            "active_variables": [],
            "active_lag_weeks": [],
        }
    elif scenario == "S1_weekly_mean":
        lag_position = 1  # lag week 3
        feature = variable_index["AH"]
        scalar = daily[:, lag_position, :, feature].mean(axis=1, dtype=np.float64)
        driver[:] = scalar[:, None]
        mask[:, :, lag_position, :, feature] = True
        specification = {
            "kind": "weekly_mean",
            "formula": "log(beta/base_beta)=coefficient*mean(AH, lag_week=3)",
            "weather_dependence": True,
            "active_variables": ["AH"],
            "active_lag_weeks": [3],
            "direction": "increasing",
        }
    elif scenario == "S2_extreme_day":
        lag_position = 3  # lag week 1
        feature = variable_index["SO2"]
        values = daily[:, lag_position, :, feature]
        extreme_day = np.argmax(values, axis=1)
        scalar = values[np.arange(t_count), extreme_day] - 0.75
        driver[:] = scalar[:, None]
        for row, day_index in enumerate(extreme_day.tolist()):
            mask[row, :, lag_position, day_index, feature] = True
        specification = {
            "kind": "extreme_day",
            "formula": "log(beta/base_beta)=coefficient*(max_day(SO2, lag_week=1)-0.75)",
            "weather_dependence": True,
            "active_variables": ["SO2"],
            "active_lag_weeks": [1],
            "extreme": "maximum",
            "direction": "increasing",
        }
    elif scenario == "S3_persistent_3day":
        lag_position = 2  # lag week 2
        feature = variable_index["RSP"]
        values = daily[:, lag_position, :, feature]
        rolling = np.stack(
            [values[:, start : start + 3].mean(axis=1, dtype=np.float64) for start in range(5)],
            axis=1,
        )
        winning_start = np.argmax(rolling, axis=1)
        scalar = rolling[np.arange(t_count), winning_start] - 0.35
        driver[:] = scalar[:, None]
        for row, start in enumerate(winning_start.tolist()):
            mask[row, :, lag_position, start : start + 3, feature] = True
        specification = {
            "kind": "persistent_3day",
            "formula": "log(beta/base_beta)=coefficient*(max_3day_mean(RSP, lag_week=2)-0.35)",
            "weather_dependence": True,
            "active_variables": ["RSP"],
            "active_lag_weeks": [2],
            "duration_days": 3,
            "direction": "increasing",
        }
    else:  # S4_interaction
        lag_position = 3
        no2_feature = variable_index["NO2"]
        uv_feature = variable_index["UV_Index"]
        no2_mean = daily[:, lag_position, :, no2_feature].mean(axis=1, dtype=np.float64)
        uv_mean = daily[:, lag_position, :, uv_feature].mean(axis=1, dtype=np.float64)
        high_no2 = np.logaddexp(0.0, no2_mean)
        low_uv = np.logaddexp(0.0, -uv_mean)
        scalar = high_no2 * low_uv - math.log(2.0) ** 2
        driver[:] = scalar[:, None]
        mask[:, :, lag_position, :, no2_feature] = True
        mask[:, :, lag_position, :, uv_feature] = True
        specification = {
            "kind": "interaction",
            "formula": "log(beta/base_beta)=coefficient*(softplus(mean(NO2))*softplus(-mean(UV_Index))-log(2)^2), lag_week=1",
            "weather_dependence": True,
            "active_variables": ["NO2", "UV_Index"],
            "active_lag_weeks": [1],
            "directions": {"NO2": "increasing", "UV_Index": "decreasing"},
            "non_additive": True,
        }

    log_effect = driver * coefficients[None, :]
    beta = _base_beta(t_count) * np.exp(log_effect)
    if not np.isfinite(beta).all() or np.any(beta <= 0.0):
        raise DailyAttentionBenchmarkError("true mechanism produced invalid beta")
    specification = {
        **specification,
        "strain_coefficients": {strain: float(coefficients[i]) for i, strain in enumerate(STRAINS)},
        "mask_semantics": "True marks daily weather cells directly used by the frozen truth functional; dynamic extrema mark only the winning day/block.",
    }
    return _MechanismEvaluation(beta, driver, log_effect, mask, specification)


def _default_initial_state() -> np.ndarray:
    susceptible = np.asarray([0.985, 0.980, 0.990], dtype=np.float64)
    infectious = np.asarray([0.005, 0.008, 0.003], dtype=np.float64)
    recovered = 1.0 - susceptible - infectious
    return np.concatenate((susceptible, infectious, recovered)).astype(np.float64)


def _core_metadata(
    *,
    scenario: str,
    n_weeks: int,
    weather_seed: int,
    observation_noise_seed: int,
    observation_noise_std: float,
    gamma: float,
    omega: float,
    rho: float,
    observation_operator: str,
    initial_state: np.ndarray,
    mechanism: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "scenario": scenario,
        "n_weeks": n_weeks,
        "weather_seed": weather_seed,
        "observation_noise_seed": observation_noise_seed,
        "weather_scale": "standardized_synthetic_units",
        "lag_week_order": list(LAG_WEEK_ORDER),
        "window_day_offsets_relative_to_outcome_end": list(DAY_OFFSETS),
        "outcome_week_excluded": True,
        "weather_variable_order": list(WEATHER_VARIABLES),
        "rich_feature_order": list(RICH_FEATURE_NAMES),
        "strain_order": list(STRAINS),
        "representations": {
            "daily_weather": [n_weeks, 4, 7, 7],
            "weekly_mean": [n_weeks, 4, 7],
            "weekly_rich_summary": [n_weeks, 4, 16],
        },
        "mechanism": dict(mechanism),
        "dynamics": {
            "gamma_per_day": gamma,
            "omega_per_day": omega,
            "rho": rho,
            "days_per_week": 7,
            "rk4_step_size_days": 1.0,
            "initial_state": initial_state.tolist(),
            "state_order": ["S_H1", "S_H3", "S_B", "I_H1", "I_H3", "I_B", "R_H1", "R_H3", "R_B"],
            "observation_operator": observation_operator,
        },
        "observation_noise": {
            "distribution": "mean_one_lognormal_multiplicative",
            "log_standard_deviation": observation_noise_std,
            "independent_of_weather_seed": True,
        },
        "hash_algorithm": "sha256(dtype+shape+C-order-bytes)",
    }


def generate_daily_attention_synthetic_benchmark(
    *,
    scenario: str,
    n_weeks: int = 104,
    weather_seed: int = 2027,
    observation_noise_seed: int = 12027,
    observation_noise_std: float = 0.03,
    gamma: float = 1.0 / 3.0,
    omega: float = 1.0 / 180.0,
    rho: float = 0.30,
    observation_operator: str = "weekly_cumulative_infection_flow",
    initial_state: np.ndarray | None = None,
) -> DailyAttentionSyntheticBenchmark:
    """Generate and immediately validate one deterministic benchmark artifact."""

    n_weeks = _require_plain_int("n_weeks", n_weeks, 1)
    weather_seed = _require_plain_int("weather_seed", weather_seed, 0)
    observation_noise_seed = _require_plain_int("observation_noise_seed", observation_noise_seed, 0)
    observation_noise_std = _require_finite_scalar("observation_noise_std", observation_noise_std, nonnegative=True)
    gamma = _require_finite_scalar("gamma", gamma, positive=True)
    omega = _require_finite_scalar("omega", omega, nonnegative=True)
    rho = _require_finite_scalar("rho", rho, positive=True)
    scenario = _normalise_scenario(scenario)
    if observation_operator not in {"point_prevalence", "weekly_cumulative_infection_flow"}:
        raise DailyAttentionBenchmarkError(f"unsupported observation_operator {observation_operator!r}")

    initial = _default_initial_state() if initial_state is None else np.asarray(initial_state)
    if initial.dtype != np.float64 or initial.shape != (9,) or not np.isfinite(initial).all():
        raise DailyAttentionBenchmarkError("initial_state must be a finite float64 array with shape (9,)")
    if np.any(initial < 0.0):
        raise DailyAttentionBenchmarkError("initial_state must be non-negative")
    mass = initial[:3] + initial[3:6] + initial[6:9]
    if not np.allclose(mass, 1.0, rtol=0.0, atol=1e-12):
        raise DailyAttentionBenchmarkError("initial_state must have unit S+I+R mass per strain")

    timeline = _generate_weather_timeline(7 * n_weeks + 21, weather_seed)
    outcome_end = 34 + 7 * np.arange(n_weeks, dtype=np.int64)
    flat_indices = 7 * np.arange(n_weeks, dtype=np.int64)[:, None] + np.arange(28, dtype=np.int64)[None, :]
    window_indices = flat_indices.reshape(n_weeks, 4, 7)
    daily_weather = timeline[flat_indices].reshape(n_weeks, 4, 7, 7)
    weekly_mean = _weekly_mean(daily_weather)
    weekly_rich = _weekly_rich_summary(daily_weather)
    truth = evaluate_true_mechanism(daily_weather, scenario)

    beta_t = torch.from_numpy(truth.beta)
    initial_t = torch.from_numpy(initial.copy())
    states_t, terminal_t, flow_t = integrate_sirs(
        beta_t,
        initial_t,
        gamma,
        omega,
        days_per_week=7,
        step_size_days=1.0,
        return_weekly_infection_flow=True,
    )
    incidence_t = predict_incidence(
        states_t,
        rho,
        gamma,
        observation_operator=observation_operator,
        days_per_week=7.0,
        weekly_infection_flow=flow_t,
    )
    states = states_t.detach().cpu().numpy()
    terminal = terminal_t.detach().cpu().numpy()
    flow = flow_t.detach().cpu().numpy()
    incidence_clean = incidence_t.detach().cpu().numpy()

    noise_rng = np.random.Generator(np.random.PCG64(observation_noise_seed))
    z = noise_rng.standard_normal((n_weeks, 3), dtype=np.float64)
    multiplier = np.exp(observation_noise_std * z - 0.5 * observation_noise_std**2)
    incidence_observed = incidence_clean * multiplier

    arrays: dict[str, np.ndarray] = {
        "daily_weather": np.ascontiguousarray(daily_weather, dtype=np.float64),
        "weekly_mean": np.ascontiguousarray(weekly_mean, dtype=np.float64),
        "weekly_rich_summary": np.ascontiguousarray(weekly_rich, dtype=np.float64),
        "true_beta": np.ascontiguousarray(truth.beta, dtype=np.float64),
        "true_mechanism_driver": np.ascontiguousarray(truth.driver, dtype=np.float64),
        "true_log_beta_effect": np.ascontiguousarray(truth.log_effect, dtype=np.float64),
        "true_mechanism_mask": np.ascontiguousarray(truth.mask, dtype=bool),
        "states": np.ascontiguousarray(states, dtype=np.float64),
        "terminal_state": np.ascontiguousarray(terminal, dtype=np.float64),
        "weekly_infection_flow": np.ascontiguousarray(flow, dtype=np.float64),
        "incidence_clean": np.ascontiguousarray(incidence_clean, dtype=np.float64),
        "incidence_observed": np.ascontiguousarray(incidence_observed, dtype=np.float64),
        "observation_noise_multiplier": np.ascontiguousarray(multiplier, dtype=np.float64),
        "outcome_end_day_index": np.ascontiguousarray(outcome_end, dtype=np.int64),
        "window_day_indices": np.ascontiguousarray(window_indices, dtype=np.int64),
    }
    core = _core_metadata(
        scenario=scenario,
        n_weeks=n_weeks,
        weather_seed=weather_seed,
        observation_noise_seed=observation_noise_seed,
        observation_noise_std=observation_noise_std,
        gamma=gamma,
        omega=omega,
        rho=rho,
        observation_operator=observation_operator,
        initial_state=initial,
        mechanism=truth.specification,
    )
    hashes = {name: _array_sha256(arrays[name]) for name in _ARRAY_KEYS}
    metadata = {
        **core,
        "array_sha256": hashes,
        "contract_sha256": _contract_sha256(core, hashes),
    }
    result = DailyAttentionSyntheticBenchmark(arrays=arrays, metadata=metadata)
    validate_daily_attention_synthetic_benchmark(result)
    return result


def validate_daily_attention_synthetic_benchmark(
    benchmark: DailyAttentionSyntheticBenchmark,
) -> None:
    """Fail closed on schema, hash, shapes, leakage, replay, or truth drift."""

    if not isinstance(benchmark, DailyAttentionSyntheticBenchmark):
        raise TypeError("benchmark must be DailyAttentionSyntheticBenchmark")
    arrays = benchmark.arrays
    metadata = benchmark.metadata
    expected_metadata_keys = {
        "schema_version",
        "pipeline_version",
        "scenario",
        "n_weeks",
        "weather_seed",
        "observation_noise_seed",
        "weather_scale",
        "lag_week_order",
        "window_day_offsets_relative_to_outcome_end",
        "outcome_week_excluded",
        "weather_variable_order",
        "rich_feature_order",
        "strain_order",
        "representations",
        "mechanism",
        "dynamics",
        "observation_noise",
        "hash_algorithm",
        "array_sha256",
        "contract_sha256",
    }
    if not isinstance(metadata, Mapping) or set(metadata) != expected_metadata_keys:
        raise DailyAttentionBenchmarkError("metadata schema keys mismatch")
    if set(arrays) != set(_ARRAY_KEYS):
        raise DailyAttentionBenchmarkError(f"array key mismatch: expected {_ARRAY_KEYS}, got {tuple(arrays)}")
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("pipeline_version") != PIPELINE_VERSION:
        raise DailyAttentionBenchmarkError("schema/pipeline version mismatch")
    scenario = metadata.get("scenario")
    if scenario not in SCENARIOS:
        raise DailyAttentionBenchmarkError("invalid scenario metadata")
    n_weeks = metadata.get("n_weeks")
    if not isinstance(n_weeks, int) or isinstance(n_weeks, bool) or n_weeks < 1:
        raise DailyAttentionBenchmarkError("invalid n_weeks metadata")
    if metadata.get("lag_week_order") != list(LAG_WEEK_ORDER):
        raise DailyAttentionBenchmarkError("lag week order must be [4,3,2,1]")
    if metadata.get("window_day_offsets_relative_to_outcome_end") != list(DAY_OFFSETS):
        raise DailyAttentionBenchmarkError("window offsets must be exactly outcome days -34..-7")
    if metadata.get("outcome_week_excluded") is not True:
        raise DailyAttentionBenchmarkError("outcome-week leakage guard is not asserted")
    if metadata.get("weather_variable_order") != list(WEATHER_VARIABLES):
        raise DailyAttentionBenchmarkError("weather variable order mismatch")
    if metadata.get("rich_feature_order") != list(RICH_FEATURE_NAMES):
        raise DailyAttentionBenchmarkError("rich feature order mismatch")
    if metadata.get("strain_order") != list(STRAINS):
        raise DailyAttentionBenchmarkError("strain order mismatch")
    if metadata.get("weather_scale") != "standardized_synthetic_units":
        raise DailyAttentionBenchmarkError("weather scale mismatch")
    expected_representations = {
        "daily_weather": [n_weeks, 4, 7, 7],
        "weekly_mean": [n_weeks, 4, 7],
        "weekly_rich_summary": [n_weeks, 4, 16],
    }
    if metadata.get("representations") != expected_representations:
        raise DailyAttentionBenchmarkError("representation metadata mismatch")
    if metadata.get("hash_algorithm") != "sha256(dtype+shape+C-order-bytes)":
        raise DailyAttentionBenchmarkError("hash algorithm mismatch")

    expected_shapes = {
        "daily_weather": (n_weeks, 4, 7, 7),
        "weekly_mean": (n_weeks, 4, 7),
        "weekly_rich_summary": (n_weeks, 4, 16),
        "true_beta": (n_weeks, 3),
        "true_mechanism_driver": (n_weeks, 3),
        "true_log_beta_effect": (n_weeks, 3),
        "true_mechanism_mask": (n_weeks, 3, 4, 7, 7),
        "states": (n_weeks, 9),
        "terminal_state": (9,),
        "weekly_infection_flow": (n_weeks, 3),
        "incidence_clean": (n_weeks, 3),
        "incidence_observed": (n_weeks, 3),
        "observation_noise_multiplier": (n_weeks, 3),
        "outcome_end_day_index": (n_weeks,),
        "window_day_indices": (n_weeks, 4, 7),
    }
    bool_keys = {"true_mechanism_mask"}
    int_keys = {"outcome_end_day_index", "window_day_indices"}
    for name, shape in expected_shapes.items():
        value = arrays[name]
        if not isinstance(value, np.ndarray) or value.shape != shape:
            raise DailyAttentionBenchmarkError(f"{name} must have shape {shape}")
        if name in bool_keys:
            if value.dtype != np.bool_:
                raise DailyAttentionBenchmarkError(f"{name} must have bool dtype")
        elif name in int_keys:
            if value.dtype != np.int64:
                raise DailyAttentionBenchmarkError(f"{name} must have int64 dtype")
        elif value.dtype != np.float64:
            raise DailyAttentionBenchmarkError(f"{name} must have float64 dtype")
        if name not in bool_keys and not np.isfinite(value).all():
            raise DailyAttentionBenchmarkError(f"{name} contains non-finite values")

    if np.any(arrays["true_beta"] <= 0.0):
        raise DailyAttentionBenchmarkError("true_beta must be strictly positive")
    if np.any(arrays["incidence_clean"] < 0.0) or np.any(arrays["incidence_observed"] < 0.0):
        raise DailyAttentionBenchmarkError("incidence must be non-negative")
    if np.any(arrays["observation_noise_multiplier"] <= 0.0):
        raise DailyAttentionBenchmarkError("noise multiplier must be strictly positive")

    outcome_end = arrays["outcome_end_day_index"]
    window_indices = arrays["window_day_indices"]
    expected_offsets = np.broadcast_to(
        np.arange(-34, -6, dtype=np.int64).reshape(1, 4, 7),
        (n_weeks, 4, 7),
    )
    if not np.array_equal(window_indices - outcome_end[:, None, None], expected_offsets):
        raise DailyAttentionBenchmarkError("window indices violate the frozen -34..-7 no-leakage contract")
    if np.any(window_indices >= outcome_end[:, None, None] - 6):
        raise DailyAttentionBenchmarkError("outcome-week weather leakage detected")
    if not np.array_equal(np.diff(outcome_end), np.full(max(n_weeks - 1, 0), 7, dtype=np.int64)):
        raise DailyAttentionBenchmarkError("outcome weeks must be exactly seven days apart")
    expected_outcome_end = 34 + 7 * np.arange(n_weeks, dtype=np.int64)
    if not np.array_equal(outcome_end, expected_outcome_end):
        raise DailyAttentionBenchmarkError("outcome day index origin mismatch")

    weather_seed = metadata.get("weather_seed")
    observation_noise_seed = metadata.get("observation_noise_seed")
    if not isinstance(weather_seed, int) or isinstance(weather_seed, bool) or weather_seed < 0:
        raise DailyAttentionBenchmarkError("invalid weather seed metadata")
    if not isinstance(observation_noise_seed, int) or isinstance(observation_noise_seed, bool) or observation_noise_seed < 0:
        raise DailyAttentionBenchmarkError("invalid observation noise seed metadata")
    replay_timeline = _generate_weather_timeline(7 * n_weeks + 21, weather_seed)
    replay_flat_indices = window_indices.reshape(n_weeks, 28)
    replay_daily = replay_timeline[replay_flat_indices].reshape(n_weeks, 4, 7, 7)
    if not np.array_equal(arrays["daily_weather"], replay_daily):
        raise DailyAttentionBenchmarkError("daily weather does not reproduce from weather_seed")

    if not np.array_equal(arrays["weekly_mean"], _weekly_mean(arrays["daily_weather"])):
        raise DailyAttentionBenchmarkError("weekly_mean is inconsistent with daily_weather")
    if not np.array_equal(arrays["weekly_rich_summary"], _weekly_rich_summary(arrays["daily_weather"])):
        raise DailyAttentionBenchmarkError("weekly_rich_summary is inconsistent with daily_weather")

    truth = evaluate_true_mechanism(arrays["daily_weather"], scenario)
    for name, replay in (
        ("true_beta", truth.beta),
        ("true_mechanism_driver", truth.driver),
        ("true_log_beta_effect", truth.log_effect),
        ("true_mechanism_mask", truth.mask),
    ):
        if not np.array_equal(arrays[name], replay):
            raise DailyAttentionBenchmarkError(f"{name} does not replay from the declared truth mechanism")
    if metadata.get("mechanism") != truth.specification:
        raise DailyAttentionBenchmarkError("mechanism metadata does not match the frozen truth functional")

    dynamics = metadata.get("dynamics")
    if not isinstance(dynamics, dict):
        raise DailyAttentionBenchmarkError("missing dynamics metadata")
    expected_dynamics_keys = {
        "gamma_per_day",
        "omega_per_day",
        "rho",
        "days_per_week",
        "rk4_step_size_days",
        "initial_state",
        "state_order",
        "observation_operator",
    }
    if set(dynamics) != expected_dynamics_keys:
        raise DailyAttentionBenchmarkError("dynamics metadata keys mismatch")
    if dynamics.get("days_per_week") != 7 or dynamics.get("rk4_step_size_days") != 1.0:
        raise DailyAttentionBenchmarkError("hard-RK4 time-step contract mismatch")
    expected_state_order = ["S_H1", "S_H3", "S_B", "I_H1", "I_H3", "I_B", "R_H1", "R_H3", "R_B"]
    if dynamics.get("state_order") != expected_state_order:
        raise DailyAttentionBenchmarkError("state order mismatch")
    if dynamics.get("observation_operator") not in {"point_prevalence", "weekly_cumulative_infection_flow"}:
        raise DailyAttentionBenchmarkError("invalid observation operator metadata")
    initial = np.asarray(dynamics.get("initial_state"), dtype=np.float64)
    if initial.shape != (9,) or not np.isfinite(initial).all() or np.any(initial < 0.0):
        raise DailyAttentionBenchmarkError("invalid initial state metadata")
    if not np.allclose(initial[:3] + initial[3:6] + initial[6:9], 1.0, rtol=0.0, atol=1e-12):
        raise DailyAttentionBenchmarkError("initial state mass mismatch")
    beta_t = torch.from_numpy(arrays["true_beta"])
    initial_t = torch.from_numpy(initial)
    states_t, terminal_t, flow_t = integrate_sirs(
        beta_t,
        initial_t,
        float(dynamics["gamma_per_day"]),
        float(dynamics["omega_per_day"]),
        days_per_week=int(dynamics["days_per_week"]),
        step_size_days=float(dynamics["rk4_step_size_days"]),
        return_weekly_infection_flow=True,
    )
    incidence_t = predict_incidence(
        states_t,
        float(dynamics["rho"]),
        float(dynamics["gamma_per_day"]),
        observation_operator=str(dynamics["observation_operator"]),
        days_per_week=float(dynamics["days_per_week"]),
        weekly_infection_flow=flow_t,
    )
    for name, replay in (
        ("states", states_t.detach().cpu().numpy()),
        ("terminal_state", terminal_t.detach().cpu().numpy()),
        ("weekly_infection_flow", flow_t.detach().cpu().numpy()),
        ("incidence_clean", incidence_t.detach().cpu().numpy()),
    ):
        if not np.array_equal(arrays[name], replay):
            raise DailyAttentionBenchmarkError(f"{name} failed exact hard-RK4 replay")
    noise_metadata = metadata.get("observation_noise")
    if not isinstance(noise_metadata, dict) or set(noise_metadata) != {
        "distribution", "log_standard_deviation", "independent_of_weather_seed"
    }:
        raise DailyAttentionBenchmarkError("observation noise metadata mismatch")
    if noise_metadata.get("distribution") != "mean_one_lognormal_multiplicative":
        raise DailyAttentionBenchmarkError("observation noise distribution mismatch")
    if noise_metadata.get("independent_of_weather_seed") is not True:
        raise DailyAttentionBenchmarkError("observation noise independence contract mismatch")
    noise_std = noise_metadata.get("log_standard_deviation")
    if not isinstance(noise_std, (int, float)) or isinstance(noise_std, bool) or not math.isfinite(float(noise_std)) or float(noise_std) < 0.0:
        raise DailyAttentionBenchmarkError("invalid observation noise standard deviation")
    noise_rng = np.random.Generator(np.random.PCG64(observation_noise_seed))
    replay_z = noise_rng.standard_normal((n_weeks, 3), dtype=np.float64)
    replay_multiplier = np.exp(float(noise_std) * replay_z - 0.5 * float(noise_std) ** 2)
    if not np.array_equal(arrays["observation_noise_multiplier"], replay_multiplier):
        raise DailyAttentionBenchmarkError("observation noise does not reproduce from observation_noise_seed")
    if not np.array_equal(
        arrays["incidence_observed"],
        arrays["incidence_clean"] * arrays["observation_noise_multiplier"],
    ):
        raise DailyAttentionBenchmarkError("observed incidence is inconsistent with clean incidence and noise")

    hashes = metadata.get("array_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(_ARRAY_KEYS):
        raise DailyAttentionBenchmarkError("array hash manifest is missing or incomplete")
    actual_hashes = {name: _array_sha256(arrays[name]) for name in _ARRAY_KEYS}
    if hashes != actual_hashes:
        raise DailyAttentionBenchmarkError("array SHA256 mismatch")
    core = {key: value for key, value in metadata.items() if key not in {"array_sha256", "contract_sha256"}}
    expected_contract = _contract_sha256(core, actual_hashes)
    if metadata.get("contract_sha256") != expected_contract:
        raise DailyAttentionBenchmarkError("contract SHA256 mismatch")


# Concise public aliases for experiment scripts.
generate_benchmark = generate_daily_attention_synthetic_benchmark
validate_benchmark = validate_daily_attention_synthetic_benchmark
