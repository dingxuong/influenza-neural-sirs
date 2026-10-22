"""Unified hard-RK4 trainer/runner for the daily-mechanism A/B/C benchmark.

Beta/mechanism truth is evaluation-only. Optimization seeds are nested numerical
repeats within a synthetic realization, never independent experimental n.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import traceback
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from SIRS_PINN_v2.analysis.daily_attention_synthetic_benchmark import (
    SCENARIOS, STRAINS, DailyAttentionSyntheticBenchmark,
    generate_daily_attention_synthetic_benchmark,
    validate_daily_attention_synthetic_benchmark,
)
from SIRS_PINN_v2.models.generic_hard_rk4 import GenericHardRK4BetaAdapter
from SIRS_PINN_v2.models.hard_rk4 import integrate_sirs
from SIRS_PINN_v2.models.hierarchical_daily_attention import HierarchicalDailyAttentionBetaNet
from SIRS_PINN_v2.models.networks import IndependentStrainAttentionBetaNet

ARTIFACT_DATE = "2026-07-23"
SCHEMA_VERSION = 1
PIPELINE_VERSION = "daily_attention_abc_runner_v1"
MODEL_ORDER = ("A", "B", "C")
MODEL_SPECS: Mapping[str, Mapping[str, Any]] = {
    "A": {"label": "weekly_mean", "representation_array": "weekly_mean",
          "architecture": "independent_strain_week_attention", "input_shape": ["T", 4, 7],
          "input_dim": 7, "hidden_dim": 23},
    "B": {"label": "weekly_rich_summary", "representation_array": "weekly_rich_summary",
          "architecture": "independent_strain_week_attention", "input_shape": ["T", 4, 16],
          "input_dim": 16, "hidden_dim": 22},
    "C": {"label": "hierarchical_daily", "representation_array": "daily_weather",
          "architecture": "hierarchical_day_within_week_attention", "input_shape": ["T", 4, 7, 7],
          "weather_dim": 7, "hidden_dim": 32, "score_hidden_dim": 16, "beta_hidden_dim": 32},
}
_SOURCE_ARRAYS = ("incidence_clean", "incidence_observed", "true_beta",
                  "true_mechanism_driver", "true_log_beta_effect", "true_mechanism_mask")
_RUN_ARRAYS = ("incidence", "beta", "states", "terminal_state", "weekly_infection_flow",
               "temporal_attention", "loss_history")


class DailyAttentionBenchmarkRunnerError(RuntimeError):
    """Runner configuration or saved-artifact contract violation."""


@dataclass(frozen=True)
class DailyAttentionBenchmarkConfig:
    scenarios: tuple[str, ...] = SCENARIOS
    optimization_seeds: tuple[int, ...] = (0, 1, 2)
    n_weeks: int = 104
    epochs: int = 1000
    learning_rate: float = 5e-4
    observation_noise_std: float = 0.03
    weather_seed: int = 2027
    observation_noise_seed: int = 12027
    variance_noise_floor_fraction: float = 0.01
    # Defaults preserve the original development benchmark. The formal
    # post-RK4 watcher overrides these with the frozen formal-v3 contract.
    gamma_per_day: float = 1.0 / 3.0
    omega_per_day: float = 1.0 / 180.0
    rho: float = 0.30
    observation_operator: str = "weekly_cumulative_infection_flow"
    dtype: str = "float64"
    device: str = "cpu"
    max_parameter_ratio: float = 1.05

    @classmethod
    def smoke(cls) -> "DailyAttentionBenchmarkConfig":
        return cls(scenarios=("S0_null", "S2_extreme_day"), optimization_seeds=(0,),
                   n_weeks=8, epochs=2, learning_rate=1e-3)


@dataclass(frozen=True)
class _TrainedRun:
    arrays: Mapping[str, np.ndarray]
    metrics: Mapping[str, Any]


class _StrictlyPositiveScalar(nn.Module):
    def __init__(self, floor: float = 1e-8) -> None:
        super().__init__()
        self.floor = float(floor)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(value) + self.floor

    def right_inverse(self, value: torch.Tensor) -> torch.Tensor:
        shifted = torch.clamp(value - self.floor, min=torch.finfo(value.dtype).tiny)
        return shifted + torch.log(-torch.expm1(-shifted))


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    header = _canonical_json({"dtype": value.dtype.str, "shape": list(value.shape)})
    return _sha256_bytes(header + b"\0" + value.tobytes(order="C"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_config(config: DailyAttentionBenchmarkConfig) -> None:
    if not isinstance(config, DailyAttentionBenchmarkConfig):
        raise TypeError("config must be DailyAttentionBenchmarkConfig")
    if not config.scenarios or len(set(config.scenarios)) != len(config.scenarios):
        raise DailyAttentionBenchmarkRunnerError("scenarios must be non-empty and unique")
    if any(value not in SCENARIOS for value in config.scenarios):
        raise DailyAttentionBenchmarkRunnerError(f"scenarios must be selected from {SCENARIOS}")
    if not config.optimization_seeds or len(set(config.optimization_seeds)) != len(config.optimization_seeds):
        raise DailyAttentionBenchmarkRunnerError("optimization_seeds must be non-empty and unique")
    for seed in config.optimization_seeds:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise DailyAttentionBenchmarkRunnerError("optimization seeds must be non-negative integers")
    for name, value, minimum in (("n_weeks", config.n_weeks, 1), ("epochs", config.epochs, 1),
                                 ("weather_seed", config.weather_seed, 0),
                                 ("observation_noise_seed", config.observation_noise_seed, 0)):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise DailyAttentionBenchmarkRunnerError(f"{name} has invalid value {value!r}")
    for name, value in (("learning_rate", config.learning_rate),
                        ("max_parameter_ratio", config.max_parameter_ratio)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
            raise DailyAttentionBenchmarkRunnerError(f"{name} must be finite and positive")
    if config.max_parameter_ratio < 1:
        raise DailyAttentionBenchmarkRunnerError("max_parameter_ratio must be >= 1")
    for name, value in (("observation_noise_std", config.observation_noise_std),
                        ("variance_noise_floor_fraction", config.variance_noise_floor_fraction)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
            raise DailyAttentionBenchmarkRunnerError(f"{name} must be finite and non-negative")
    for name, value, strict in (("gamma_per_day", config.gamma_per_day, True),
                                ("omega_per_day", config.omega_per_day, False),
                                ("rho", config.rho, True)):
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(float(value))
                or (float(value) <= 0 if strict else float(value) < 0)):
            raise DailyAttentionBenchmarkRunnerError(f"{name} has invalid value {value!r}")
    if config.observation_operator not in {"point_prevalence", "weekly_cumulative_infection_flow"}:
        raise DailyAttentionBenchmarkRunnerError(
            "observation_operator must be point_prevalence or weekly_cumulative_infection_flow")
    if config.dtype not in {"float32", "float64"}:
        raise DailyAttentionBenchmarkRunnerError("dtype must be float32 or float64")
    try:
        torch.device(config.device)
    except (TypeError, RuntimeError) as exc:
        raise DailyAttentionBenchmarkRunnerError(f"invalid device {config.device!r}") from exc
    if str(config.device).startswith("cuda") and not torch.cuda.is_available():
        raise DailyAttentionBenchmarkRunnerError("CUDA was requested but is unavailable")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model(model_id: str) -> nn.Module:
    if model_id == "A":
        model = IndependentStrainAttentionBetaNet(7, hidden_dim=23, seq_len=4,
                                                   num_heads=1, attention_dropout=0.0)
    elif model_id == "B":
        model = IndependentStrainAttentionBetaNet(16, hidden_dim=22, seq_len=4,
                                                   num_heads=1, attention_dropout=0.0)
    elif model_id == "C":
        model = HierarchicalDailyAttentionBetaNet(weather_dim=7, hidden_dim=32,
            score_hidden_dim=16, beta_hidden_dim=32, dropout=0.0)
    else:
        raise DailyAttentionBenchmarkRunnerError(f"unknown model_id {model_id!r}")
    if model_id in {"A", "B"}:
        for branch in model.branches.values():
            parametrize.register_parametrization(branch, "beta_0", _StrictlyPositiveScalar())
    return model


def _model_manifest(max_ratio: float) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    counts = []
    for model_id in MODEL_ORDER:
        count = sum(p.numel() for p in _build_model(model_id).parameters() if p.requires_grad)
        counts.append(count)
        result[model_id] = {**MODEL_SPECS[model_id], "trainable_parameter_count": count}
    ratio = max(counts) / min(counts)
    if ratio > max_ratio:
        raise DailyAttentionBenchmarkRunnerError(
            f"parameter fairness failed: max/min={ratio:.6f} > {max_ratio:.6f}")
    for item in result.values():
        item["parameter_count_max_to_min_ratio"] = ratio
    return result


def _standardize_environment(array: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    value = np.asarray(array, dtype=np.float64)
    axes = tuple(range(value.ndim - 1))
    mean = value.mean(axis=axes, keepdims=True)
    std = value.std(axis=axes, keepdims=True)
    scale = np.where(std > 1e-12, std, 1.0)
    return np.ascontiguousarray((value - mean) / scale), {
        "scope": "within_realization_per_feature", "axes": list(axes),
        "zero_variance_scale_replaced_by_one": True,
        "mean_sha256": _array_sha256(mean), "scale_sha256": _array_sha256(scale),
    }


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x, y = np.asarray(x, dtype=np.float64).reshape(-1), np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return None
    value = float(np.corrcoef(x, y)[0, 1])
    return value if math.isfinite(value) else None


def _r2(truth: np.ndarray, prediction: np.ndarray) -> float | None:
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    if denominator <= 1e-30:
        return None
    value = 1.0 - float(np.sum((truth - prediction) ** 2)) / denominator
    return value if math.isfinite(value) else None


def _by_strain(values: Sequence[float | None]) -> dict[str, float | None]:
    return {strain: values[index] for index, strain in enumerate(STRAINS)}


def _recovery_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    difference = prediction - truth
    rmse = np.sqrt(np.mean(difference ** 2, axis=0))
    mae = np.mean(np.abs(difference), axis=0)
    ratio = np.mean(prediction, axis=0) / np.maximum(np.mean(truth, axis=0), 1e-30)
    return {
        "rmse": _by_strain([float(x) for x in rmse]),
        "mae": _by_strain([float(x) for x in mae]),
        "correlation": _by_strain([_pearson(truth[:, i], prediction[:, i]) for i in range(3)]),
        "scale_ratio": _by_strain([float(x) for x in ratio]),
        "pooled_rmse": float(np.sqrt(np.mean(difference ** 2))),
        "pooled_correlation": _pearson(truth, prediction),
    }


def _incidence_metrics(clean: np.ndarray, observed: np.ndarray,
                       prediction: np.ndarray) -> dict[str, Any]:
    clean_rmse = np.sqrt(np.mean((prediction - clean) ** 2, axis=0))
    observed_rmse = np.sqrt(np.mean((prediction - observed) ** 2, axis=0))
    return {
        "clean_r2": _by_strain([_r2(clean[:, i], prediction[:, i]) for i in range(3)]),
        "observed_r2": _by_strain([_r2(observed[:, i], prediction[:, i]) for i in range(3)]),
        "clean_rmse": _by_strain([float(x) for x in clean_rmse]),
        "observed_rmse": _by_strain([float(x) for x in observed_rmse]),
        "pooled_clean_r2": _r2(clean, prediction),
        "pooled_observed_r2": _r2(observed, prediction),
    }


def _effective_temporal_attention(model_id: str, attention: Any) -> np.ndarray:
    if model_id in {"A", "B"}:
        if not isinstance(attention, torch.Tensor) or tuple(attention.shape[1:]) != (3, 4):
            raise DailyAttentionBenchmarkRunnerError("weekly attention shape contract failed")
        value = attention.detach().cpu().numpy()[..., None] / 7.0
        value = np.broadcast_to(value, (*value.shape[:-1], 7)).copy()
    else:
        if not isinstance(attention, dict) or "effective_day" not in attention:
            raise DailyAttentionBenchmarkRunnerError("hierarchical attention contract failed")
        value = attention["effective_day"].detach().cpu().numpy()
    if value.ndim != 4 or value.shape[1:] != (3, 4, 7):
        raise DailyAttentionBenchmarkRunnerError("temporal attention must have shape (T,3,4,7)")
    if (not np.isfinite(value).all() or np.any(value < 0) or
            not np.allclose(value.sum(axis=(2, 3)), 1.0, atol=1e-6)):
        raise DailyAttentionBenchmarkRunnerError("temporal attention is not a probability map")
    return np.ascontiguousarray(value, dtype=np.float64)


def _mechanism_metrics(true_beta: np.ndarray, predicted_beta: np.ndarray,
                       true_driver: np.ndarray, true_log_effect: np.ndarray,
                       true_mask: np.ndarray, attention: np.ndarray) -> dict[str, Any]:
    temporal_mask = np.any(true_mask, axis=-1)
    flat_attention = attention.reshape(attention.shape[0], 3, -1)
    flat_mask = temporal_mask.reshape(temporal_mask.shape[0], 3, -1)
    active = flat_mask.any(axis=-1)
    if bool(active.any()):
        mass = np.sum(flat_attention * flat_mask, axis=-1)[active]
        top = np.argmax(flat_attention, axis=-1)
        hit = np.take_along_axis(flat_mask, top[..., None], axis=-1).squeeze(-1)[active]
        localization = {
            "applicable": True, "active_temporal_cells": int(flat_mask.sum()),
            "attention_mass_on_true_temporal_support": float(mass.mean()),
            "top1_temporal_hit_rate": float(hit.mean()),
        }
    else:
        localization = {"applicable": False, "active_temporal_cells": 0,
                        "attention_mass_on_true_temporal_support": None,
                        "top1_temporal_hit_rate": None}
    entropy = -np.sum(flat_attention * np.log(np.maximum(flat_attention, 1e-30)), axis=-1)
    predicted_log = np.log(np.maximum(predicted_beta, 1e-30))
    predicted_centered = predicted_log - predicted_log.mean(axis=0, keepdims=True)
    true_log = np.log(np.maximum(true_beta, 1e-30))
    true_centered = true_log - true_log.mean(axis=0, keepdims=True)
    return {
        "driver_correlation": _by_strain([_pearson(true_driver[:, i], predicted_beta[:, i])
                                           for i in range(3)]),
        "log_effect_correlation": _by_strain([_pearson(true_log_effect[:, i], predicted_centered[:, i])
                                               for i in range(3)]),
        "centered_log_beta_rmse": _by_strain([
            float(np.sqrt(np.mean((predicted_centered[:, i] - true_centered[:, i]) ** 2)))
            for i in range(3)]),
        "temporal_localization": localization,
        "attention_normalized_entropy_mean": float((entropy / math.log(28)).mean()),
        "attention_max_weight_mean": float(flat_attention.max(axis=-1).mean()),
        "interpretation_boundary": "attention_is_pooling_diagnostic_not_causal_or_mechanistic_evidence",
    }


def _physics_metrics(beta: torch.Tensor, states: torch.Tensor, terminal: torch.Tensor,
                     initial: torch.Tensor, gamma: float, omega: float) -> dict[str, Any]:
    all_states = torch.cat((states, terminal.unsqueeze(0)), dim=0)
    mass = all_states[:, :3] + all_states[:, 3:6] + all_states[:, 6:9]
    replay_states, replay_terminal = integrate_sirs(
        beta, initial, gamma, omega, days_per_week=7, step_size_days=1.0)
    defect = torch.max(torch.abs(torch.cat((states - replay_states,
                                            (terminal - replay_terminal).unsqueeze(0)))))
    return {
        "min_state": float(all_states.min().detach().cpu()),
        "negative_state_count": int((all_states < 0).sum().detach().cpu()),
        "max_mass_error": float(torch.max(torch.abs(mass - 1)).detach().cpu()),
        "max_one_step_defect": float(defect.detach().cpu()),
        "operator": "GenericHardRK4BetaAdapter/integrate_sirs; 7x1-day RK4 steps per outcome week",
    }


def _train_single_run(*, benchmark: DailyAttentionSyntheticBenchmark, model_id: str,
                      optimization_seed: int,
                      config: DailyAttentionBenchmarkConfig) -> _TrainedRun:
    validate_daily_attention_synthetic_benchmark(benchmark)
    _seed_everything(optimization_seed)
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    device = torch.device(config.device)
    dynamics = benchmark.metadata["dynamics"]
    environment_array, normalization = _standardize_environment(
        benchmark.arrays[MODEL_SPECS[model_id]["representation_array"]])
    environment = torch.as_tensor(environment_array, dtype=dtype, device=device)
    target = torch.as_tensor(benchmark.arrays["incidence_observed"], dtype=dtype, device=device)
    initial = torch.as_tensor(dynamics["initial_state"], dtype=dtype, device=device)
    model = _build_model(model_id).to(device=device, dtype=dtype)
    adapter = GenericHardRK4BetaAdapter(
        model, gamma=float(dynamics["gamma_per_day"]), omega=float(dynamics["omega_per_day"]),
        rho=float(dynamics["rho"]), observation_operator=str(dynamics["observation_operator"])
    ).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=config.learning_rate)
    variance = torch.var(target, dim=0, unbiased=False)
    floor = config.variance_noise_floor_fraction * torch.mean(target ** 2, dim=0)
    scale = torch.clamp(variance + floor, min=torch.finfo(dtype).eps)
    history = []
    adapter.train()
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        output = adapter(environment, initial)
        loss = torch.mean((output.incidence - target) ** 2 / scale)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    adapter.eval()
    with torch.no_grad():
        output = adapter(environment, initial)
    prediction = output.incidence.detach().cpu().numpy().astype(np.float64)
    beta = output.betas.detach().cpu().numpy().astype(np.float64)
    attention = _effective_temporal_attention(model_id, output.attention)
    metrics = {
        "training": {"epochs_budget": config.epochs, "epochs_completed": len(history),
                     "learning_rate": config.learning_rate,
                     "loss_mode": "variance_normalized_incidence_only",
                     "initial_loss": history[0], "final_loss": history[-1],
                     "target": "incidence_observed", "beta_truth_used_for_optimization": False,
                     "mechanism_truth_used_for_optimization": False,
                     "normalization": normalization},
        "incidence": _incidence_metrics(benchmark.arrays["incidence_clean"],
                                         benchmark.arrays["incidence_observed"], prediction),
        "beta_recovery": _recovery_metrics(benchmark.arrays["true_beta"], beta),
        "physics": _physics_metrics(output.betas, output.states, output.terminal, initial,
                                     float(dynamics["gamma_per_day"]),
                                     float(dynamics["omega_per_day"])),
        "mechanism_location": _mechanism_metrics(
            benchmark.arrays["true_beta"], beta, benchmark.arrays["true_mechanism_driver"],
            benchmark.arrays["true_log_beta_effect"], benchmark.arrays["true_mechanism_mask"],
            attention),
    }
    arrays = {
        "incidence": np.ascontiguousarray(prediction), "beta": np.ascontiguousarray(beta),
        "states": np.ascontiguousarray(output.states.detach().cpu().numpy(), dtype=np.float64),
        "terminal_state": np.ascontiguousarray(output.terminal.detach().cpu().numpy(), dtype=np.float64),
        "weekly_infection_flow": np.ascontiguousarray(output.weekly_flow.detach().cpu().numpy(), dtype=np.float64),
        "temporal_attention": attention,
        "loss_history": np.ascontiguousarray(np.asarray(history, dtype=np.float64)),
    }
    return _TrainedRun(arrays=arrays, metrics=metrics)


def _run_id(scenario: str, model_id: str, seed: int) -> str:
    return f"{scenario}__model-{model_id}__opt-seed-{seed}"


def _safe_key(value: str) -> str:
    return value.replace("-", "_").replace(".", "_")


def _run_daily_attention_benchmark_unlocked(
    config: DailyAttentionBenchmarkConfig,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    trainer: Callable[..., _TrainedRun] | None = None,
) -> dict[str, Any]:
    """Run the paired design and atomically write audited JSON/NPZ artifacts."""
    _validate_config(config)
    model_manifest = _model_manifest(config.max_parameter_ratio)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path, npz_path = root / "benchmark_results.json", root / "benchmark_arrays.npz"
    if not overwrite and (json_path.exists() or npz_path.exists()):
        raise FileExistsError("artifacts exist; pass overwrite=True to replace the exact two files")
    train = _train_single_run if trainer is None else trainer
    arrays: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}

    for scenario in config.scenarios:
        benchmark: DailyAttentionSyntheticBenchmark | None = None
        source_error: Exception | None = None
        try:
            benchmark = generate_daily_attention_synthetic_benchmark(
                scenario=scenario, n_weeks=config.n_weeks,
                weather_seed=config.weather_seed,
                observation_noise_seed=config.observation_noise_seed,
                observation_noise_std=config.observation_noise_std,
                gamma=config.gamma_per_day, omega=config.omega_per_day,
                rho=config.rho, observation_operator=config.observation_operator)
            validate_daily_attention_synthetic_benchmark(benchmark)
            sources[scenario] = {
                "status": "success", "contract_sha256": benchmark.metadata["contract_sha256"],
                "weather_seed": config.weather_seed,
                "observation_noise_seed": config.observation_noise_seed,
                "gamma_per_day": config.gamma_per_day,
                "omega_per_day": config.omega_per_day,
                "rho": config.rho,
                "observation_operator": config.observation_operator,
                "independent_realization_id":
                    f"weather-{config.weather_seed}_noise-{config.observation_noise_seed}",
            }
            for name in _SOURCE_ARRAYS:
                arrays[f"source__{_safe_key(scenario)}__{name}"] = np.ascontiguousarray(
                    benchmark.arrays[name])
        except Exception as exc:
            source_error = exc
            sources[scenario] = {"status": "failed",
                                 "error": {"type": type(exc).__name__, "message": str(exc)}}

        for model_id in MODEL_ORDER:
            for seed in config.optimization_seeds:
                run_id = _run_id(scenario, model_id, seed)
                base = {
                    "run_id": run_id, "scenario": scenario, "model_id": model_id,
                    "optimization_seed": seed,
                    "optimization_seed_role": "nested_numerical_repeat_not_independent_n",
                    "budget_contract": {"epochs": config.epochs,
                                        "learning_rate": config.learning_rate,
                                        "loss_mode": "variance_normalized_incidence_only"},
                }
                if benchmark is None:
                    records.append({**base, "status": "failed",
                        "error": {"type": "SourceBenchmarkFailure", "message": str(source_error),
                                  "traceback": None}, "array_keys": {}, "metrics": None})
                    continue
                try:
                    trained = train(benchmark=benchmark, model_id=model_id,
                                    optimization_seed=seed, config=config)
                    keys = {}
                    for name in _RUN_ARRAYS:
                        if name not in trained.arrays:
                            raise DailyAttentionBenchmarkRunnerError(
                                f"trainer omitted required array {name!r}")
                        key = f"run__{_safe_key(run_id)}__{name}"
                        value = np.ascontiguousarray(trained.arrays[name])
                        if value.dtype == object or not np.isfinite(value).all():
                            raise DailyAttentionBenchmarkRunnerError(f"invalid run array {name!r}")
                        arrays[key], keys[name] = value, key
                    records.append({**base, "status": "success", "error": None,
                                    "array_keys": keys, "metrics": trained.metrics})
                except Exception as exc:
                    records.append({**base, "status": "failed",
                        "error": {"type": type(exc).__name__, "message": str(exc),
                                  "traceback": "".join(traceback.format_exception(
                                      type(exc), exc, exc.__traceback__))[-8000:]},
                        "array_keys": {}, "metrics": None})

    scheduled = len(config.scenarios) * len(MODEL_ORDER) * len(config.optimization_seeds)
    if len(records) != scheduled:
        raise DailyAttentionBenchmarkRunnerError("internal error: a scheduled seed was dropped")
    array_hashes = {key: _array_sha256(value) for key, value in sorted(arrays.items())}
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "pipeline_version": PIPELINE_VERSION,
        "artifact_date": ARTIFACT_DATE,
        "status": "completed" if all(r["status"] == "success" for r in records)
                  else "completed_with_failures",
        "config": asdict(config),
        "operator_contract": {"adapter": "GenericHardRK4BetaAdapter", "days_per_week": 7,
            "rk4_step_size_days": 1.0,
            "gamma_per_day": config.gamma_per_day,
            "omega_per_day": config.omega_per_day,
            "rho": config.rho,
            "observation_operator": config.observation_operator,
            "initial_state": "fixed_known_synthetic_truth_shared_across_A_B_C",
            "observation_target": "incidence_observed"},
        "statistical_contract": {
            "independent_unit": "synthetic_weather_and_observation_noise_realization",
            "optimization_seeds_are_nested_repeats": True,
            "optimization_seeds_are_independent_n": False,
            "failed_seeds_retained": True,
            "aggregation_rule":
                "aggregate optimization seeds within realization before inference across realizations"},
        "model_specs": model_manifest, "source_benchmarks": sources,
        "scheduled_run_count": scheduled,
        "success_count": sum(r["status"] == "success" for r in records),
        "failure_count": sum(r["status"] == "failed" for r in records),
        "records": records, "array_sha256": array_hashes,
        "npz_file": npz_path.name, "json_file": json_path.name,
    }
    manifest["contract_sha256"] = _sha256_bytes(_canonical_json(manifest))
    temp_npz, temp_json = root / ".benchmark_arrays.npz.tmp", root / ".benchmark_results.json.tmp"
    with temp_npz.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    manifest["npz_sha256"] = _file_sha256(temp_npz)
    manifest["artifact_sha256"] = _sha256_bytes(_canonical_json({
        "contract_sha256": manifest["contract_sha256"], "npz_sha256": manifest["npz_sha256"]}))
    temp_json.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temp_npz.replace(npz_path)
    temp_json.replace(json_path)
    validate_daily_attention_benchmark_artifacts(root)
    return manifest



def _create_benchmark_run_lock(root: Path) -> Path:
    """Create a fail-closed inter-process lock for one output directory.

    The formal watcher can be re-armed while an older watcher is still asleep.
    A manifest-exists check alone is racy in that situation: two processes can
    both observe an empty directory and train the same benchmark concurrently.
    An exclusive lock file makes the first process the only writer.  The lock is
    deliberately fail-closed if a process dies unexpectedly; manual cleanup is
    safer than silently mixing or overwriting scientific artifacts.
    """
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".benchmark_run.lock"
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise FileExistsError(
            f"benchmark output lock exists; refusing concurrent execution: {lock_path}"
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "pid": os.getpid(),
                "output_dir": str(root.resolve()),
                "pipeline_version": PIPELINE_VERSION,
            }, sort_keys=True) + "\n")
    except Exception:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return lock_path


def run_daily_attention_benchmark(
    config: DailyAttentionBenchmarkConfig,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    trainer: Callable[..., _TrainedRun] | None = None,
) -> dict[str, Any]:
    """Run one benchmark under an exclusive, fail-closed output lock."""
    root = Path(output_dir)
    lock_path = _create_benchmark_run_lock(root)
    try:
        return _run_daily_attention_benchmark_unlocked(
            config, root, overwrite=overwrite, trainer=trainer)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass

def validate_daily_attention_benchmark_artifacts(output_dir: str | Path) -> dict[str, Any]:
    """Fail closed on schedule completeness, hashes, shapes, and seed roles."""
    root = Path(output_dir)
    json_path, npz_path = root / "benchmark_results.json", root / "benchmark_arrays.npz"
    if not json_path.is_file() or not npz_path.is_file():
        raise DailyAttentionBenchmarkRunnerError("both JSON and NPZ artifacts are required")
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != SCHEMA_VERSION or
            manifest.get("pipeline_version") != PIPELINE_VERSION):
        raise DailyAttentionBenchmarkRunnerError("schema/pipeline version mismatch")
    if manifest.get("artifact_date") != ARTIFACT_DATE:
        raise DailyAttentionBenchmarkRunnerError("artifact date mismatch")
    raw_config = dict(manifest["config"])
    raw_config["scenarios"] = tuple(raw_config["scenarios"])
    raw_config["optimization_seeds"] = tuple(raw_config["optimization_seeds"])
    config = DailyAttentionBenchmarkConfig(**raw_config)
    _validate_config(config)
    expected_ids = {_run_id(scenario, model, seed) for scenario in config.scenarios
                    for model in MODEL_ORDER for seed in config.optimization_seeds}
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != len(expected_ids):
        raise DailyAttentionBenchmarkRunnerError("record count does not match scheduled design")
    actual_ids = [record.get("run_id") for record in records]
    if len(set(actual_ids)) != len(actual_ids) or set(actual_ids) != expected_ids:
        raise DailyAttentionBenchmarkRunnerError("run IDs are missing, duplicated, or unexpected")
    statistical = manifest.get("statistical_contract", {})
    if (statistical.get("optimization_seeds_are_nested_repeats") is not True or
            statistical.get("optimization_seeds_are_independent_n") is not False or
            statistical.get("failed_seeds_retained") is not True):
        raise DailyAttentionBenchmarkRunnerError("optimization-seed statistical contract mismatch")
    successes = [record for record in records if record.get("status") == "success"]
    failures = [record for record in records if record.get("status") == "failed"]
    if len(successes) + len(failures) != len(records):
        raise DailyAttentionBenchmarkRunnerError("record status must be success or failed")
    if (manifest.get("scheduled_run_count") != len(expected_ids) or
            manifest.get("success_count") != len(successes) or
            manifest.get("failure_count") != len(failures)):
        raise DailyAttentionBenchmarkRunnerError("scheduled/success/failure count mismatch")
    if any(record.get("optimization_seed_role") !=
           "nested_numerical_repeat_not_independent_n" for record in records):
        raise DailyAttentionBenchmarkRunnerError("record-level seed role mismatch")
    if manifest.get("model_specs") != _model_manifest(config.max_parameter_ratio):
        raise DailyAttentionBenchmarkRunnerError("model spec or parameter count drift")
    if _file_sha256(npz_path) != manifest.get("npz_sha256"):
        raise DailyAttentionBenchmarkRunnerError("NPZ file SHA256 mismatch")
    with np.load(npz_path, allow_pickle=False) as archive:
        actual_keys = set(archive.files)
        hashes = manifest.get("array_sha256")
        if not isinstance(hashes, dict) or actual_keys != set(hashes):
            raise DailyAttentionBenchmarkRunnerError("NPZ key manifest mismatch")
        for key in archive.files:
            if archive[key].dtype == object or _array_sha256(archive[key]) != hashes[key]:
                raise DailyAttentionBenchmarkRunnerError(f"NPZ array hash mismatch for {key}")
        for record in successes:
            keys = record.get("array_keys")
            if not isinstance(keys, dict) or set(keys) != set(_RUN_ARRAYS):
                raise DailyAttentionBenchmarkRunnerError("success array contract mismatch")
            if not set(keys.values()).issubset(actual_keys):
                raise DailyAttentionBenchmarkRunnerError("success references missing arrays")
            n = config.n_weeks
            shapes = {"incidence": (n, 3), "beta": (n, 3), "states": (n, 9),
                      "terminal_state": (9,), "weekly_infection_flow": (n, 3),
                      "temporal_attention": (n, 3, 4, 7),
                      "loss_history": (config.epochs,)}
            for name, shape in shapes.items():
                if archive[keys[name]].shape != shape:
                    raise DailyAttentionBenchmarkRunnerError(
                        f"shape mismatch for {record['run_id']}:{name}")
        if any(record.get("array_keys") != {} or record.get("metrics") is not None
               for record in failures):
            raise DailyAttentionBenchmarkRunnerError(
                "failed records must not contain fabricated arrays or metrics")
    core = {key: value for key, value in manifest.items()
            if key not in {"contract_sha256", "npz_sha256", "artifact_sha256"}}
    expected_contract = _sha256_bytes(_canonical_json(core))
    if manifest.get("contract_sha256") != expected_contract:
        raise DailyAttentionBenchmarkRunnerError("manifest contract SHA256 mismatch")
    expected_artifact = _sha256_bytes(_canonical_json({
        "contract_sha256": expected_contract, "npz_sha256": manifest["npz_sha256"]}))
    if manifest.get("artifact_sha256") != expected_artifact:
        raise DailyAttentionBenchmarkRunnerError("artifact SHA256 mismatch")
    return manifest


def _parse_csv(value: str, cast: Callable[[str], Any]) -> tuple[Any, ...]:
    items = tuple(cast(item.strip()) for item in value.split(",") if item.strip())
    if not items:
        raise argparse.ArgumentTypeError("value must contain at least one item")
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="2 scenarios x 3 models x 1 seed x 2 epochs")
    parser.add_argument("--scenarios", type=str, default=None)
    parser.add_argument("--optimization-seeds", type=str, default=None)
    parser.add_argument("--n-weeks", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gamma-per-day", type=float, default=None)
    parser.add_argument("--omega-per-day", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--observation-operator",
                        choices=("point_prevalence", "weekly_cumulative_infection_flow"),
                        default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", choices=("float32", "float64"), default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = DailyAttentionBenchmarkConfig.smoke() if args.smoke else DailyAttentionBenchmarkConfig()
    overrides = asdict(config)
    if args.scenarios is not None:
        overrides["scenarios"] = _parse_csv(args.scenarios, str)
    if args.optimization_seeds is not None:
        overrides["optimization_seeds"] = _parse_csv(args.optimization_seeds, int)
    for name in ("n_weeks", "epochs", "learning_rate", "gamma_per_day",
                 "omega_per_day", "rho", "observation_operator", "device", "dtype"):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    manifest = run_daily_attention_benchmark(
        DailyAttentionBenchmarkConfig(**overrides), args.output_dir, overwrite=args.overwrite)
    print(json.dumps({"status": manifest["status"], "artifact_date": ARTIFACT_DATE,
                      "scheduled": manifest["scheduled_run_count"],
                      "success": manifest["success_count"],
                      "failed": manifest["failure_count"],
                      "output_dir": str(args.output_dir.resolve())}, ensure_ascii=False))
    return 0 if manifest["failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ARTIFACT_DATE", "DailyAttentionBenchmarkConfig",
           "DailyAttentionBenchmarkRunnerError", "MODEL_ORDER", "MODEL_SPECS",
           "run_daily_attention_benchmark", "validate_daily_attention_benchmark_artifacts"]
