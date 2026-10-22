"""Versioned, resumable H-DLB hard-RK4 benchmark runner.

This module is separate from the frozen A/B/C Attention producer and core
trainer. It trains only the smooth daily lag-basis challenger on the same
synthetic source and records per-run checkpoints, telemetry, terminal arrays
and fail-closed aggregate artifacts. Synthetic beta/mechanism truth is
post-hoc evaluation only, never an optimisation or checkpoint-selection input.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import traceback
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from SIRS_PINN_v2.analysis import run_daily_attention_benchmark as core
from SIRS_PINN_v2.analysis.daily_attention_synthetic_benchmark import (
    SCENARIOS, DailyAttentionSyntheticBenchmark,
    generate_daily_attention_synthetic_benchmark,
    validate_daily_attention_synthetic_benchmark,
)
from SIRS_PINN_v2.models.daily_lag_basis import DailyLagBasisBetaNet
from SIRS_PINN_v2.models.generic_hard_rk4 import GenericHardRK4BetaAdapter

ARTIFACT_DATE = "2026-07-30"
PIPELINE_VERSION = "daily_dlb_hard_rk4_resumable_runner_v1"
MODEL_ID = "H_DLB"
RUN_ARRAYS = ("incidence", "beta", "states", "terminal_state", "weekly_infection_flow", "loss_history")
SOURCE_ARRAYS = ("incidence_clean", "incidence_observed", "true_beta", "true_mechanism_driver", "true_log_beta_effect", "true_mechanism_mask")


class DailyDLBFairBenchmarkError(RuntimeError):
    pass


@dataclass(frozen=True)
class DailyDLBFairBenchmarkConfig:
    scenarios: tuple[str, ...] = SCENARIOS
    optimization_seeds: tuple[int, ...] = (0, 1, 2)
    n_weeks: int = 104
    epochs: int = 1000
    learning_rate: float = 5e-4
    observation_noise_std: float = 0.03
    weather_seed: int = 2027
    observation_noise_seed: int = 12027
    variance_noise_floor_fraction: float = 0.01
    gamma_per_day: float = 0.25
    omega_per_day: float = 0.003703703703704
    rho: float = 1.62
    observation_operator: str = "point_prevalence"
    dtype: str = "float64"
    device: str = "cuda"
    checkpoint_every_epochs: int = 25
    reference_attention_output: str | None = None

    @classmethod
    def smoke(cls) -> "DailyDLBFairBenchmarkConfig":
        return cls(scenarios=("S0_null",), optimization_seeds=(0,), n_weeks=4, epochs=2,
                   learning_rate=1e-3, weather_seed=17, observation_noise_seed=31,
                   device="cpu", dtype="float64", checkpoint_every_epochs=1)


def _json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def _array_hash(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    return _hash(_json({"dtype": value.dtype.str, "shape": list(value.shape)}) + b"\0" + value.tobytes())


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(value), allow_pickle=False)
    temp.replace(path)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    torch.save(dict(value), temp)
    temp.replace(path)


def _seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _validate(config: DailyDLBFairBenchmarkConfig) -> None:
    if not isinstance(config, DailyDLBFairBenchmarkConfig): raise TypeError("config must be DailyDLBFairBenchmarkConfig")
    if not config.scenarios or len(set(config.scenarios)) != len(config.scenarios) or any(s not in SCENARIOS for s in config.scenarios):
        raise DailyDLBFairBenchmarkError("invalid scenarios")
    if not config.optimization_seeds or len(set(config.optimization_seeds)) != len(config.optimization_seeds) or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in config.optimization_seeds):
        raise DailyDLBFairBenchmarkError("invalid optimization seeds")
    nonnegative_integer_fields = ("weather_seed", "observation_noise_seed")
    positive_integer_fields = ("n_weeks", "epochs", "checkpoint_every_epochs")
    for name in nonnegative_integer_fields:
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise DailyDLBFairBenchmarkError(f"invalid {name}")
    for name in positive_integer_fields:
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise DailyDLBFairBenchmarkError(f"invalid {name}")
    for name in ("learning_rate", "observation_noise_std", "variance_noise_floor_fraction", "gamma_per_day", "omega_per_day", "rho"):
        value = float(getattr(config, name))
        if not math.isfinite(value) or value < 0 or (name in {"learning_rate", "gamma_per_day", "rho"} and value <= 0):
            raise DailyDLBFairBenchmarkError(f"invalid {name}")
    if config.dtype not in {"float32", "float64"} or config.observation_operator not in {"point_prevalence", "weekly_cumulative_infection_flow"}:
        raise DailyDLBFairBenchmarkError("invalid dtype or observation operator")
    if str(config.device).startswith("cuda") and not torch.cuda.is_available():
        raise DailyDLBFairBenchmarkError("CUDA requested but unavailable")


def _spec() -> dict[str, Any]:
    n = DailyLagBasisBetaNet().parameter_count()
    if n != 11_718 or max(n, 11_436) / min(n, 11_436) > 1.05:
        raise DailyDLBFairBenchmarkError("DLB parameter fairness contract failed")
    return {"model_id": MODEL_ID, "representation_array": "daily_weather", "architecture": "fixed_smooth_daily_lag_basis_shared_encoder_strain_specific_heads", "input_shape": ["T", 4, 7, 7], "num_lag_basis": 6, "trainable_parameter_count": n, "ratio_vs_frozen_h_att_11436": max(n, 11_436) / min(n, 11_436), "attention_claim": "none"}


def _standardize(array: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    value = np.asarray(array, dtype=np.float64); axes = tuple(range(value.ndim - 1))
    mean = value.mean(axis=axes, keepdims=True); std = value.std(axis=axes, keepdims=True)
    scale = np.where(std > 1e-12, std, 1.0)
    return np.ascontiguousarray((value - mean) / scale), {"scope": "within_realization_per_feature", "axes": list(axes), "mean_sha256": _array_hash(mean), "scale_sha256": _array_hash(scale), "zero_variance_scale_replaced_by_one": True}


def _run_id(scenario: str, seed: int) -> str:
    return f"{scenario}__model-{MODEL_ID}__opt-seed-{seed}"


def _safe(value: str) -> str:
    return value.replace("-", "_").replace(".", "_")


def _reference(config: DailyDLBFairBenchmarkConfig) -> dict[str, Any]:
    if config.reference_attention_output is None:
        return {"status": "not_matched", "reason": "no_reference_attention_output_provided"}
    manifest = core.validate_daily_attention_benchmark_artifacts(config.reference_attention_output)
    fields = ("n_weeks", "epochs", "learning_rate", "observation_noise_std", "weather_seed", "observation_noise_seed", "variance_noise_floor_fraction", "gamma_per_day", "omega_per_day", "rho", "observation_operator", "dtype")
    mismatch = {x: (manifest["config"].get(x), getattr(config, x)) for x in fields if (not math.isclose(float(manifest["config"].get(x)), float(getattr(config, x)), rel_tol=0.0, abs_tol=1e-12) if x in {"learning_rate", "observation_noise_std", "variance_noise_floor_fraction", "gamma_per_day", "omega_per_day", "rho"} else manifest["config"].get(x) != getattr(config, x))}
    if manifest["status"] != "completed" or manifest["failure_count"] or mismatch:
        raise DailyDLBFairBenchmarkError(f"reference Attention contract mismatch: {mismatch}")
    if not set(config.scenarios).issubset(manifest["config"]["scenarios"]) or not set(config.optimization_seeds).issubset(manifest["config"]["optimization_seeds"]):
        raise DailyDLBFairBenchmarkError("reference Attention artifact lacks requested scenario or seed")
    return {"status": "matched", "root": str(Path(config.reference_attention_output).resolve()), "contract_sha256": manifest["contract_sha256"], "artifact_sha256": manifest["artifact_sha256"], "source_contracts": {s: manifest["source_benchmarks"][s]["contract_sha256"] for s in config.scenarios}}


def _root_contract(config: DailyDLBFairBenchmarkConfig, reference: Mapping[str, Any]) -> dict[str, Any]:
    return {"pipeline_version": PIPELINE_VERSION, "config": asdict(config), "model_spec": _spec(), "reference_attention": dict(reference), "optimization_seed_role": "nested_numerical_repeat_not_independent_n", "truth_policy": {"beta_truth_used_for_optimization": False, "mechanism_truth_used_for_optimization": False, "beta_truth_used_for_checkpoint_selection": False, "mechanism_truth_used_for_checkpoint_selection": False}, "state_policy": {"multiple_shooting": False, "future_or_holdout_incidence_state_anchoring": False, "final_full_single_shooting_reevaluation_required": True}, "checkpoint_policy": {"last_epoch_is_only_evaluation_output": True, "best_checkpoint_observability_only": True, "checkpoint_every_epochs": config.checkpoint_every_epochs}}


def _root_setup(root: Path, config: DailyDLBFairBenchmarkConfig, reference: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    contract = _root_contract(config, reference); sha = _hash(_json(contract)); path = root / "dlb_runner_contract.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if _hash(_json(existing)) != sha: raise DailyDLBFairBenchmarkError("existing root contract mismatch; refusing mixed resume")
    else: _atomic_json(path, contract)
    return contract, sha


def _progress(root: Path, sha: str, status: str, scheduled: int, current: str | None = None) -> None:
    complete = failed = 0
    for p in (root / "runs").glob("*/status.json") if (root / "runs").exists() else ():
        s = json.loads(p.read_text(encoding="utf-8")).get("status"); complete += int(s == "completed"); failed += int(s == "failed")
    _atomic_json(root / "progress.json", {"status": status, "updated_utc": _now(), "config_sha256": sha, "scheduled_run_count": scheduled, "completed_run_count": complete, "failed_run_count": failed, "current_run_id": current})


def _checkpoint(model: DailyLagBasisBetaNet, optimizer: torch.optim.Optimizer, epoch: int, history: list[float], best: float) -> dict[str, Any]:
    return {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "next_epoch": epoch, "loss_history": list(history), "best_loss": best, "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore(value: Mapping[str, Any]) -> None:
    random.setstate(value["rng_python"]); np.random.set_state(value["rng_numpy"]); torch.set_rng_state(value["rng_torch"])
    if torch.cuda.is_available() and value.get("rng_cuda") is not None: torch.cuda.set_rng_state_all(value["rng_cuda"])


def _base(scenario: str, seed: int, sha: str, config: DailyDLBFairBenchmarkConfig) -> dict[str, Any]:
    return {"run_id": _run_id(scenario, seed), "scenario": scenario, "model_id": MODEL_ID, "optimization_seed": seed, "optimization_seed_role": "nested_numerical_repeat_not_independent_n", "config_sha256": sha, "epochs_budget": config.epochs, "future_or_holdout_incidence_state_anchoring": False, "final_single_shooting_required": True}


def _load_done(run_dir: Path, sha: str, epochs: int) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    status_path = run_dir / "status.json"
    if not status_path.exists(): return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("config_sha256") != sha: raise DailyDLBFairBenchmarkError(f"run contract mismatch: {run_dir.name}")
    if status.get("status") != "completed": return None
    required = ("metrics.json", "arrays.npz", "loss_history.npy", "checkpoint_last.pt", "checkpoint_best.pt")
    if not all((run_dir / x).is_file() for x in required): raise DailyDLBFairBenchmarkError(f"completed evidence missing: {run_dir.name}")
    archive = np.load(run_dir / "arrays.npz"); arrays = {x: np.ascontiguousarray(archive[x]) for x in RUN_ARRAYS if x in archive.files}
    if set(arrays) != set(RUN_ARRAYS) or arrays["loss_history"].shape != (epochs,): raise DailyDLBFairBenchmarkError(f"array contract mismatch: {run_dir.name}")
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")), arrays


def _train(benchmark: DailyAttentionSyntheticBenchmark, scenario: str, seed: int, config: DailyDLBFairBenchmarkConfig, root: Path, sha: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    run_dir = root / "runs" / _run_id(scenario, seed); existing = _load_done(run_dir, sha, config.epochs)
    if existing is not None:
        print(f"[daily-dlb] reuse completed {_run_id(scenario, seed)}", flush=True); return existing
    run_dir.mkdir(parents=True, exist_ok=True); _atomic_json(run_dir / "status.json", {**_base(scenario, seed, sha, config), "status": "running", "started_utc": _now()})
    validate_daily_attention_synthetic_benchmark(benchmark); dtype = torch.float64 if config.dtype == "float64" else torch.float32; device = torch.device(config.device)
    x_np, normalization = _standardize(benchmark.arrays["daily_weather"]); x = torch.as_tensor(x_np, dtype=dtype, device=device); target = torch.as_tensor(benchmark.arrays["incidence_observed"], dtype=dtype, device=device)
    dynamics = benchmark.metadata["dynamics"]; initial = torch.as_tensor(dynamics["initial_state"], dtype=dtype, device=device)
    _seed(seed); model = DailyLagBasisBetaNet().to(device=device, dtype=dtype); adapter = GenericHardRK4BetaAdapter(model, gamma=float(dynamics["gamma_per_day"]), omega=float(dynamics["omega_per_day"]), rho=float(dynamics["rho"]), observation_operator=str(dynamics["observation_operator"])).to(device=device, dtype=dtype); optimizer = torch.optim.Adam(adapter.parameters(), lr=config.learning_rate)
    variance = torch.var(target, dim=0, unbiased=False); floor = config.variance_noise_floor_fraction * torch.mean(target ** 2, dim=0); scale = torch.clamp(variance + floor, min=torch.finfo(dtype).eps)
    history: list[float] = []; best = math.inf; start = 0; last = run_dir / "checkpoint_last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device); model.load_state_dict(saved["model_state_dict"]); optimizer.load_state_dict(saved["optimizer_state_dict"]); start = int(saved["next_epoch"]); history = [float(x) for x in saved["loss_history"]]; best = float(saved["best_loss"]); _restore(saved)
        if start != len(history) or not 0 <= start <= config.epochs: raise DailyDLBFairBenchmarkError(f"invalid checkpoint: {_run_id(scenario, seed)}")
        print(f"[daily-dlb] resume {_run_id(scenario, seed)} at {start}/{config.epochs}", flush=True)
    else: print(f"[daily-dlb] start {_run_id(scenario, seed)} on {device}/{dtype}", flush=True)
    adapter.train()
    for epoch in range(start, config.epochs):
        optimizer.zero_grad(set_to_none=True); out = adapter(x, initial); loss = torch.mean((out.incidence - target) ** 2 / scale)
        if not bool(torch.isfinite(loss)): raise FloatingPointError("non-finite training loss")
        loss.backward(); optimizer.step(); value = float(loss.detach().cpu()); history.append(value)
        if value < best:
            best = value; _atomic_torch(run_dir / "checkpoint_best.pt", _checkpoint(model, optimizer, epoch + 1, history, best))
        if (epoch + 1) % config.checkpoint_every_epochs == 0 or epoch + 1 == config.epochs:
            _atomic_torch(last, _checkpoint(model, optimizer, epoch + 1, history, best)); _atomic_npy(run_dir / "loss_history.npy", np.asarray(history, dtype=np.float64)); _atomic_json(run_dir / "telemetry.json", {"epoch_completed": epoch + 1, "epochs_budget": config.epochs, "latest_loss": value, "best_loss": best, "updated_utc": _now()}); print(f"[daily-dlb] {_run_id(scenario, seed)} epoch {epoch + 1}/{config.epochs} loss={value:.8g} best={best:.8g}", flush=True)
    adapter.eval()
    with torch.no_grad(): final = adapter(x, initial)
    prediction = np.ascontiguousarray(final.incidence.detach().cpu().numpy(), dtype=np.float64); beta = np.ascontiguousarray(final.betas.detach().cpu().numpy(), dtype=np.float64)
    arrays = {"incidence": prediction, "beta": beta, "states": np.ascontiguousarray(final.states.detach().cpu().numpy(), dtype=np.float64), "terminal_state": np.ascontiguousarray(final.terminal.detach().cpu().numpy(), dtype=np.float64), "weekly_infection_flow": np.ascontiguousarray(final.weekly_flow.detach().cpu().numpy(), dtype=np.float64), "loss_history": np.asarray(history, dtype=np.float64)}
    metrics = {"training": {"epochs_budget": config.epochs, "epochs_completed": len(history), "learning_rate": config.learning_rate, "loss_mode": "variance_normalized_incidence_only", "initial_loss": history[0], "final_loss": history[-1], "best_loss_observability_only": best, "evaluation_checkpoint": "last_epoch_only", "target": "incidence_observed", "beta_truth_used_for_optimization": False, "mechanism_truth_used_for_optimization": False, "beta_truth_used_for_checkpoint_selection": False, "mechanism_truth_used_for_checkpoint_selection": False, "normalization": normalization}, "incidence": core._incidence_metrics(benchmark.arrays["incidence_clean"], benchmark.arrays["incidence_observed"], prediction), "beta_recovery": core._recovery_metrics(benchmark.arrays["true_beta"], beta), "physics": core._physics_metrics(final.betas, final.states, final.terminal, initial, float(dynamics["gamma_per_day"]), float(dynamics["omega_per_day"])), "representation_diagnostics": {"kind": "fixed_smooth_daily_lag_basis_not_attention", "num_lag_basis": 6, "lag_days": 28, "source_lag_order": "oldest_to_most_recent; frozen source offsets -34..-7", "causal_claim": "none"}, "single_shooting_reevaluation": {"required": True, "performed": True, "multiple_shooting": False, "future_or_holdout_incidence_state_anchoring": False}}
    _atomic_npz(run_dir / "arrays.npz", arrays); _atomic_npy(run_dir / "loss_history.npy", arrays["loss_history"]); _atomic_json(run_dir / "metrics.json", metrics); _atomic_json(run_dir / "status.json", {**_base(scenario, seed, sha, config), "status": "completed", "completed_utc": _now(), "array_sha256": {k: _array_hash(v) for k,v in arrays.items()}})
    return metrics, arrays


def _finalize(root: Path, config: DailyDLBFairBenchmarkConfig, contract: Mapping[str, Any], sha: str, sources: Mapping[str, Any], records: list[dict[str, Any]], arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    success = [r for r in records if r["status"] == "success"]; failed = [r for r in records if r["status"] == "failed"]
    manifest: dict[str, Any] = {"artifact_date": ARTIFACT_DATE, "pipeline_version": PIPELINE_VERSION, "status": "completed" if not failed else "completed_with_failures", "config": asdict(config), "runner_contract_sha256": sha, "model_spec": _spec(), "statistical_contract": {"optimization_seed_role": "nested_numerical_repeat_not_independent_n", "optimization_seeds_are_independent_n": False, "all_scheduled_runs_retained": True}, "truth_policy": contract["truth_policy"], "source_benchmarks": dict(sources), "records": records, "scheduled_run_count": len(records), "success_count": len(success), "failure_count": len(failed), "array_sha256": {k: _array_hash(v) for k,v in arrays.items()}}
    manifest["contract_sha256"] = _hash(_json(manifest)); _atomic_npz(root / "benchmark_arrays.npz", arrays); manifest["npz_sha256"] = _file_hash(root / "benchmark_arrays.npz"); manifest["artifact_sha256"] = _hash(_json({"contract_sha256": manifest["contract_sha256"], "npz_sha256": manifest["npz_sha256"]})); _atomic_json(root / "benchmark_results.json", manifest)
    return manifest


def validate_daily_dlb_fair_benchmark_artifacts(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir); json_path = root / "benchmark_results.json"; npz_path = root / "benchmark_arrays.npz"; contract_path = root / "dlb_runner_contract.json"
    if not json_path.is_file() or not npz_path.is_file() or not contract_path.is_file(): raise DailyDLBFairBenchmarkError("terminal JSON, NPZ and root contract are required")
    manifest = json.loads(json_path.read_text(encoding="utf-8")); contract = json.loads(contract_path.read_text(encoding="utf-8")); config = DailyDLBFairBenchmarkConfig(**manifest["config"]); _validate(config)
    if manifest.get("runner_contract_sha256") != _hash(_json(contract)): raise DailyDLBFairBenchmarkError("root contract hash mismatch")
    if manifest.get("model_spec") != _spec(): raise DailyDLBFairBenchmarkError("model spec drift")
    expected = {(s, seed) for s in config.scenarios for seed in config.optimization_seeds}; records = manifest.get("records", [])
    if len(records) != len(expected) or {(r.get("scenario"),r.get("optimization_seed")) for r in records} != expected or any(r.get("model_id") != MODEL_ID or r.get("optimization_seed_role") != "nested_numerical_repeat_not_independent_n" for r in records): raise DailyDLBFairBenchmarkError("scheduled record contract mismatch")
    success = [r for r in records if r.get("status") == "success"]; failed = [r for r in records if r.get("status") == "failed"]
    if len(success) != manifest.get("success_count") or len(failed) != manifest.get("failure_count") or manifest.get("scheduled_run_count") != len(expected): raise DailyDLBFairBenchmarkError("count contract mismatch")
    if manifest.get("status") == "completed" and failed: raise DailyDLBFairBenchmarkError("completed artifact contains failed runs")
    archive = np.load(npz_path); keys = set(archive.files)
    if set(manifest.get("array_sha256", {})) != keys: raise DailyDLBFairBenchmarkError("array hash key mismatch")
    for k in keys:
        if _array_hash(archive[k]) != manifest["array_sha256"][k]: raise DailyDLBFairBenchmarkError(f"array hash mismatch: {k}")
    for scenario in config.scenarios:
        prefix = f"source__{_safe(scenario)}__"
        if not {prefix+x for x in SOURCE_ARRAYS}.issubset(keys): raise DailyDLBFairBenchmarkError(f"missing source arrays for {scenario}")
    shapes = {"incidence": (config.n_weeks,3), "beta": (config.n_weeks,3), "states": (config.n_weeks,9), "terminal_state": (9,), "weekly_infection_flow": (config.n_weeks,3), "loss_history": (config.epochs,)}
    for r in success:
        run_keys = r.get("array_keys")
        if not isinstance(run_keys, dict) or set(run_keys) != set(RUN_ARRAYS) or not set(run_keys.values()).issubset(keys): raise DailyDLBFairBenchmarkError("successful run array contract mismatch")
        if any(archive[run_keys[n]].shape != shape for n,shape in shapes.items()): raise DailyDLBFairBenchmarkError("successful run shape mismatch")
        p = r["metrics"]["physics"]
        if p["max_mass_error"] > 5e-6 or p["max_one_step_defect"] > 2e-6 or p["min_state"] < -6e-5 or p["negative_state_count"] != 0: raise DailyDLBFairBenchmarkError("hard-RK4 physics gate failed")
        shooting = r["metrics"]["single_shooting_reevaluation"]
        if shooting != {"required":True,"performed":True,"multiple_shooting":False,"future_or_holdout_incidence_state_anchoring":False}: raise DailyDLBFairBenchmarkError("single-shooting contract failed")
        train = r["metrics"]["training"]
        if train["epochs_completed"] != config.epochs or train["evaluation_checkpoint"] != "last_epoch_only" or train["beta_truth_used_for_optimization"] or train["mechanism_truth_used_for_optimization"]: raise DailyDLBFairBenchmarkError("training truth/checkpoint contract failed")
    if any(r.get("array_keys") != {} or r.get("metrics") is not None for r in failed): raise DailyDLBFairBenchmarkError("failed record fabricated artifacts")
    core_manifest = {k:v for k,v in manifest.items() if k not in {"contract_sha256","npz_sha256","artifact_sha256"}}
    csha = _hash(_json(core_manifest))
    if manifest.get("contract_sha256") != csha or manifest.get("npz_sha256") != _file_hash(npz_path) or manifest.get("artifact_sha256") != _hash(_json({"contract_sha256":csha,"npz_sha256":manifest["npz_sha256"]})): raise DailyDLBFairBenchmarkError("terminal hash contract failed")
    return manifest


def run_daily_dlb_fair_benchmark(config: DailyDLBFairBenchmarkConfig, output_dir: str | Path) -> dict[str, Any]:
    _validate(config); root = Path(output_dir); root.mkdir(parents=True, exist_ok=True); reference = _reference(config); contract, sha = _root_setup(root, config, reference); lock = root / ".daily_dlb_benchmark.lock"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError as exc: raise FileExistsError(f"DLB benchmark lock exists: {lock}") from exc
    scheduled = len(config.scenarios) * len(config.optimization_seeds)
    try:
        if (root / "benchmark_results.json").is_file() or (root / "benchmark_arrays.npz").is_file():
            result = validate_daily_dlb_fair_benchmark_artifacts(root); print(f"[daily-dlb] terminal artifact already validated: {result['status']}", flush=True); return result
        _progress(root, sha, "running", scheduled); arrays: dict[str,np.ndarray] = {}; records: list[dict[str,Any]] = []; sources: dict[str,Any] = {}
        for scenario in config.scenarios:
            try:
                bench = generate_daily_attention_synthetic_benchmark(scenario=scenario,n_weeks=config.n_weeks,weather_seed=config.weather_seed,observation_noise_seed=config.observation_noise_seed,observation_noise_std=config.observation_noise_std,gamma=config.gamma_per_day,omega=config.omega_per_day,rho=config.rho,observation_operator=config.observation_operator); validate_daily_attention_synthetic_benchmark(bench)
                if reference["status"] == "matched" and bench.metadata["contract_sha256"] != reference["source_contracts"][scenario]: raise DailyDLBFairBenchmarkError(f"source realization mismatch: {scenario}")
                sources[scenario] = {"status":"success","contract_sha256":bench.metadata["contract_sha256"],"weather_seed":config.weather_seed,"observation_noise_seed":config.observation_noise_seed,"gamma_per_day":config.gamma_per_day,"omega_per_day":config.omega_per_day,"rho":config.rho,"observation_operator":config.observation_operator,"independent_realization_id":f"weather-{config.weather_seed}_noise-{config.observation_noise_seed}"}
                for n in SOURCE_ARRAYS: arrays[f"source__{_safe(scenario)}__{n}"] = np.ascontiguousarray(bench.arrays[n])
            except Exception as exc:
                bench = None; sources[scenario] = {"status":"failed","error":{"type":type(exc).__name__,"message":str(exc)}}
            for seed in config.optimization_seeds:
                run_id = _run_id(scenario,seed)
                if bench is None:
                    records.append({"run_id":run_id,"scenario":scenario,"model_id":MODEL_ID,"optimization_seed":seed,"optimization_seed_role":"nested_numerical_repeat_not_independent_n","status":"failed","error":sources[scenario]["error"],"array_keys":{},"metrics":None}); continue
                _progress(root,sha,"running",scheduled,run_id)
                try:
                    metrics, result = _train(bench,scenario,seed,config,root,sha); run_keys={}
                    for n,v in result.items():
                        k=f"run__{_safe(scenario)}__model_{MODEL_ID}__opt_seed_{seed}__{n}"; arrays[k]=np.ascontiguousarray(v); run_keys[n]=k
                    records.append({"run_id":run_id,"scenario":scenario,"model_id":MODEL_ID,"optimization_seed":seed,"optimization_seed_role":"nested_numerical_repeat_not_independent_n","status":"success","error":None,"array_keys":run_keys,"metrics":metrics})
                except Exception as exc:
                    run_dir=root/"runs"/run_id; _atomic_json(run_dir/"status.json",{**_base(scenario,seed,sha,config),"status":"failed","failed_utc":_now(),"error":{"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()[-8000:]}}); print(f"[daily-dlb] FAILED {run_id}: {type(exc).__name__}: {exc}",flush=True); records.append({"run_id":run_id,"scenario":scenario,"model_id":MODEL_ID,"optimization_seed":seed,"optimization_seed_role":"nested_numerical_repeat_not_independent_n","status":"failed","error":{"type":type(exc).__name__,"message":str(exc)},"array_keys":{},"metrics":None})
        manifest=_finalize(root,config,contract,sha,sources,records,arrays); _progress(root,sha,manifest["status"],scheduled); print(f"[daily-dlb] terminal status={manifest['status']} success={manifest['success_count']} failed={manifest['failure_count']}",flush=True); return validate_daily_dlb_fair_benchmark_artifacts(root)
    finally: lock.unlink(missing_ok=True)


def _csv(value: str, cast: Any) -> tuple[Any, ...]:
    result = tuple(cast(v.strip()) for v in value.split(",") if v.strip())
    if not result: raise argparse.ArgumentTypeError("non-empty CSV required")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--smoke",action="store_true"); parser.add_argument("--scenarios"); parser.add_argument("--optimization-seeds"); parser.add_argument("--n-weeks",type=int); parser.add_argument("--epochs",type=int); parser.add_argument("--learning-rate",type=float); parser.add_argument("--device"); parser.add_argument("--dtype",choices=("float32","float64")); parser.add_argument("--checkpoint-every-epochs",type=int); parser.add_argument("--reference-attention-output")
    args=parser.parse_args(argv); config=DailyDLBFairBenchmarkConfig.smoke() if args.smoke else DailyDLBFairBenchmarkConfig(); values=asdict(config)
    if args.scenarios is not None: values["scenarios"]=_csv(args.scenarios,str)
    if args.optimization_seeds is not None: values["optimization_seeds"]=_csv(args.optimization_seeds,int)
    for name in ("n_weeks","epochs","learning_rate","device","dtype","checkpoint_every_epochs","reference_attention_output"):
        if getattr(args,name) is not None: values[name]=getattr(args,name)
    result=run_daily_dlb_fair_benchmark(DailyDLBFairBenchmarkConfig(**values),args.output_dir); print(json.dumps({"status":result["status"],"scheduled":result["scheduled_run_count"],"success":result["success_count"],"failed":result["failure_count"],"output_dir":str(args.output_dir.resolve())},ensure_ascii=False)); return 0 if not result["failure_count"] else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__=["DailyDLBFairBenchmarkConfig","DailyDLBFairBenchmarkError","MODEL_ID","run_daily_dlb_fair_benchmark","validate_daily_dlb_fair_benchmark_artifacts"]

