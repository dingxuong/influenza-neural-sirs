"""Resumable, observable hard-RK4 runner for the daily Attention A/B/C benchmark.

This module intentionally leaves ``run_daily_attention_benchmark.py`` unchanged.
It records atomic per-run state, telemetry and checkpoints, then delegates final
aggregate-artifact construction to the original audited runner.  Synthetic beta
and mechanism truth remain evaluation-only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
    DailyAttentionSyntheticBenchmark,
    generate_daily_attention_synthetic_benchmark,
    validate_daily_attention_synthetic_benchmark,
)
from SIRS_PINN_v2.models.generic_hard_rk4 import GenericHardRK4BetaAdapter

RUNNER_SCHEMA_VERSION = 1
RUNNER_PIPELINE_VERSION = "daily_attention_abc_resumable_runner_v1"
RUNS_DIRECTORY = "runs"
ROOT_CONTRACT_FILE = "resumable_runner_contract.json"
ROOT_PROGRESS_FILE = "progress.json"
LOCK_FILE = ".resumable_benchmark_run.lock"


class ResumableDailyAttentionError(core.DailyAttentionBenchmarkRunnerError):
    """Raised when resumable-run evidence is incomplete or incompatible."""


class RecordedRunFailure(ResumableDailyAttentionError):
    """A terminal failed run that must remain in the statistical denominator."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.ascontiguousarray(value), allow_pickle=False)
    temporary.replace(path)


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(dict(value), temporary)
    temporary.replace(path)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _config_payload(config: core.DailyAttentionBenchmarkConfig,
                    checkpoint_every_epochs: int) -> dict[str, Any]:
    return {
        "runner_schema_version": RUNNER_SCHEMA_VERSION,
        "runner_pipeline_version": RUNNER_PIPELINE_VERSION,
        "base_config": asdict(config),
        "checkpoint_every_epochs": checkpoint_every_epochs,
        "checkpoint_contents": ["model_state_dict", "optimizer_state_dict", "next_epoch",
                                "loss_history", "best_loss", "rng_state"],
    }


def _config_sha256(config: core.DailyAttentionBenchmarkConfig,
                   checkpoint_every_epochs: int) -> str:
    return _sha256_bytes(_canonical_json(_config_payload(config, checkpoint_every_epochs)))


def _run_path(root: Path, run_id: str) -> Path:
    return root / RUNS_DIRECTORY / run_id


def _run_id(scenario: str, model_id: str, seed: int) -> str:
    return core._run_id(scenario, model_id, seed)


def _ensure_valid_interval(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ResumableDailyAttentionError("checkpoint_every_epochs must be a positive integer")


def _create_lock(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lock = root / LOCK_FILE
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise FileExistsError(
            f"resumable benchmark lock exists; refusing concurrent execution: {lock}"
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "created_utc": _utc_now(),
                                     "pipeline_version": RUNNER_PIPELINE_VERSION},
                                    sort_keys=True) + "\n")
    except Exception:
        lock.unlink(missing_ok=True)
        raise
    return lock


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _capture_rng() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _checkpoint_payload(*, adapter: GenericHardRK4BetaAdapter,
                        optimizer: torch.optim.Optimizer, next_epoch: int,
                        loss_history: list[float], best_loss: float,
                        config_sha256: str, run_id: str) -> dict[str, Any]:
    return {"schema_version": RUNNER_SCHEMA_VERSION, "pipeline_version": RUNNER_PIPELINE_VERSION,
            "config_sha256": config_sha256, "run_id": run_id, "next_epoch": next_epoch,
            "loss_history": list(loss_history), "best_loss": float(best_loss),
            "model_state_dict": adapter.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": _capture_rng()}


def _write_root_progress(root: Path, *, config_sha256: str, status: str,
                         current: Mapping[str, Any] | None, scheduled: int) -> None:
    run_root = root / RUNS_DIRECTORY
    completed = failed = running = 0
    if run_root.exists():
        for status_path in run_root.glob("*/status.json"):
            try:
                run_status = json.loads(status_path.read_text(encoding="utf-8")).get("status")
            except (OSError, json.JSONDecodeError):
                continue
            completed += run_status == "completed"
            failed += run_status == "failed"
            running += run_status == "running"
    _atomic_json(root / ROOT_PROGRESS_FILE, {
        "schema_version": RUNNER_SCHEMA_VERSION, "pipeline_version": RUNNER_PIPELINE_VERSION,
        "config_sha256": config_sha256, "updated_utc": _utc_now(), "status": status,
        "scheduled_run_count": scheduled, "completed_run_count": completed,
        "failed_run_count": failed, "running_run_count": running, "current": current,
    })


def _run_base(*, scenario: str, model_id: str, optimization_seed: int,
              config_sha256: str, config: core.DailyAttentionBenchmarkConfig) -> dict[str, Any]:
    return {"schema_version": RUNNER_SCHEMA_VERSION, "pipeline_version": RUNNER_PIPELINE_VERSION,
            "config_sha256": config_sha256, "run_id": _run_id(scenario, model_id, optimization_seed),
            "scenario": scenario, "model_id": model_id, "optimization_seed": optimization_seed,
            "device": config.device, "dtype": config.dtype, "epochs_budget": config.epochs,
            "checkpoint_contract": "model+optimizer+epoch+loss_history+rng"}


def _validate_completed_run(run_dir: Path, *, run_id: str, config_sha256: str,
                            epochs: int) -> core._TrainedRun:
    status_path, arrays_path, metrics_path = (run_dir / "status.json", run_dir / "arrays.npz",
                                               run_dir / "metrics.json")
    if not all(path.is_file() for path in (status_path, arrays_path, metrics_path)):
        raise ResumableDailyAttentionError(f"completed run evidence is incomplete: {run_id}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (status.get("status") != "completed" or status.get("run_id") != run_id or
            status.get("config_sha256") != config_sha256 or
            metrics_payload.get("config_sha256") != config_sha256 or
            status.get("arrays_sha256") != _file_sha256(arrays_path)):
        raise ResumableDailyAttentionError(f"completed run contract mismatch: {run_id}")
    with np.load(arrays_path, allow_pickle=False) as archive:
        if set(archive.files) != set(core._RUN_ARRAYS):
            raise ResumableDailyAttentionError(f"completed run array keys mismatch: {run_id}")
        arrays = {name: np.ascontiguousarray(archive[name]) for name in core._RUN_ARRAYS}
    if arrays["loss_history"].shape != (epochs,) or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ResumableDailyAttentionError(f"completed run numerical contract mismatch: {run_id}")
    return core._TrainedRun(arrays=arrays, metrics=metrics_payload["metrics"])


def _train_resumable_run(*, benchmark: DailyAttentionSyntheticBenchmark, model_id: str,
                         optimization_seed: int, config: core.DailyAttentionBenchmarkConfig,
                         run_dir: Path, config_sha256: str, checkpoint_every_epochs: int,
                         root: Path, scheduled: int) -> core._TrainedRun:
    validate_daily_attention_synthetic_benchmark(benchmark)
    run_id = _run_id(benchmark.metadata["scenario"], model_id, optimization_seed)
    core._seed_everything(optimization_seed)
    dtype = torch.float64 if config.dtype == "float64" else torch.float32
    device = torch.device(config.device)
    dynamics = benchmark.metadata["dynamics"]
    environment_array, normalization = core._standardize_environment(
        benchmark.arrays[core.MODEL_SPECS[model_id]["representation_array"]])
    environment = torch.as_tensor(environment_array, dtype=dtype, device=device)
    target = torch.as_tensor(benchmark.arrays["incidence_observed"], dtype=dtype, device=device)
    initial = torch.as_tensor(dynamics["initial_state"], dtype=dtype, device=device)
    model = core._build_model(model_id).to(device=device, dtype=dtype)
    adapter = GenericHardRK4BetaAdapter(
        model, gamma=float(dynamics["gamma_per_day"]), omega=float(dynamics["omega_per_day"]),
        rho=float(dynamics["rho"]), observation_operator=str(dynamics["observation_operator"]),
    ).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=config.learning_rate)
    variance = torch.var(target, dim=0, unbiased=False)
    floor = config.variance_noise_floor_fraction * torch.mean(target ** 2, dim=0)
    scale = torch.clamp(variance + floor, min=torch.finfo(dtype).eps)
    last_checkpoint = run_dir / "checkpoint_last.pt"
    history: list[float] = []
    best_loss = math.inf
    start_epoch = 0
    if last_checkpoint.is_file():
        checkpoint = torch.load(last_checkpoint, map_location=device)
        if (checkpoint.get("config_sha256") != config_sha256 or checkpoint.get("run_id") != run_id or
                checkpoint.get("next_epoch") is None):
            raise ResumableDailyAttentionError(f"checkpoint contract mismatch: {run_id}")
        adapter.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["next_epoch"])
        history = [float(x) for x in checkpoint["loss_history"]]
        best_loss = float(checkpoint["best_loss"])
        if start_epoch != len(history) or not (0 <= start_epoch <= config.epochs):
            raise ResumableDailyAttentionError(f"checkpoint epoch/history mismatch: {run_id}")
        _restore_rng(checkpoint["rng_state"])
    base = _run_base(scenario=benchmark.metadata["scenario"], model_id=model_id,
                     optimization_seed=optimization_seed, config_sha256=config_sha256, config=config)
    _atomic_json(run_dir / "status.json", {**base, "status": "running", "started_utc": _utc_now(),
        "resumed_from_epoch": start_epoch, "last_epoch": start_epoch, "best_loss": (best_loss if math.isfinite(best_loss) else None)})
    adapter.train()
    for epoch in range(start_epoch, config.epochs):
        optimizer.zero_grad(set_to_none=True)
        output = adapter(environment, initial)
        loss = torch.mean((output.incidence - target) ** 2 / scale)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
        loss.backward()
        for parameter in adapter.parameters():
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch + 1}")
        optimizer.step()
        scalar_loss = float(loss.detach().cpu())
        history.append(scalar_loss)
        best_loss = min(best_loss, scalar_loss)
        completed = epoch + 1
        if completed % checkpoint_every_epochs == 0 or completed == config.epochs:
            checkpoint = _checkpoint_payload(adapter=adapter, optimizer=optimizer, next_epoch=completed,
                loss_history=history, best_loss=best_loss, config_sha256=config_sha256, run_id=run_id)
            _atomic_torch(last_checkpoint, checkpoint)
            _atomic_torch(run_dir / "checkpoint_best.pt", checkpoint)
            _atomic_npy(run_dir / "loss_history.npy", np.asarray(history, dtype=np.float64))
            current = {"run_id": run_id, "scenario": benchmark.metadata["scenario"],
                       "model_id": model_id, "optimization_seed": optimization_seed,
                       "epoch_completed": completed, "epochs_budget": config.epochs,
                       "loss": scalar_loss, "best_loss": best_loss, "device": config.device,
                       "dtype": config.dtype}
            _atomic_json(run_dir / "progress.json", {**base, "status": "running",
                         "updated_utc": _utc_now(), **current})
            _atomic_json(run_dir / "status.json", {**base, "status": "running",
                         "updated_utc": _utc_now(), "last_epoch": completed,
                         "best_loss": best_loss, "last_loss": scalar_loss})
            _write_root_progress(root, config_sha256=config_sha256, status="running",
                                 current=current, scheduled=scheduled)
            print(f"[attention-resumable] {run_id} epoch={completed}/{config.epochs} "
                  f"loss={scalar_loss:.8g} best={best_loss:.8g}", flush=True)
    adapter.eval()
    with torch.no_grad():
        output = adapter(environment, initial)
    prediction = output.incidence.detach().cpu().numpy().astype(np.float64)
    beta = output.betas.detach().cpu().numpy().astype(np.float64)
    attention = core._effective_temporal_attention(model_id, output.attention)
    metrics = {
        "training": {"epochs_budget": config.epochs, "epochs_completed": len(history),
                     "learning_rate": config.learning_rate,
                     "loss_mode": "variance_normalized_incidence_only",
                     "initial_loss": history[0], "final_loss": history[-1], "best_loss": best_loss,
                     "target": "incidence_observed", "beta_truth_used_for_optimization": False,
                     "mechanism_truth_used_for_optimization": False, "normalization": normalization},
        "incidence": core._incidence_metrics(benchmark.arrays["incidence_clean"],
                                               benchmark.arrays["incidence_observed"], prediction),
        "beta_recovery": core._recovery_metrics(benchmark.arrays["true_beta"], beta),
        "physics": core._physics_metrics(output.betas, output.states, output.terminal, initial,
                                          float(dynamics["gamma_per_day"]), float(dynamics["omega_per_day"])),
        "mechanism_location": core._mechanism_metrics(
            benchmark.arrays["true_beta"], beta, benchmark.arrays["true_mechanism_driver"],
            benchmark.arrays["true_log_beta_effect"], benchmark.arrays["true_mechanism_mask"], attention),
    }
    arrays = {"incidence": np.ascontiguousarray(prediction), "beta": np.ascontiguousarray(beta),
        "states": np.ascontiguousarray(output.states.detach().cpu().numpy(), dtype=np.float64),
        "terminal_state": np.ascontiguousarray(output.terminal.detach().cpu().numpy(), dtype=np.float64),
        "weekly_infection_flow": np.ascontiguousarray(output.weekly_flow.detach().cpu().numpy(), dtype=np.float64),
        "temporal_attention": np.ascontiguousarray(attention),
        "loss_history": np.ascontiguousarray(np.asarray(history, dtype=np.float64))}
    arrays_path = run_dir / "arrays.npz"
    _atomic_npz(arrays_path, arrays)
    _atomic_json(run_dir / "metrics.json", {"schema_version": RUNNER_SCHEMA_VERSION,
        "pipeline_version": RUNNER_PIPELINE_VERSION, "config_sha256": config_sha256,
        "run_id": run_id, "metrics": metrics})
    _atomic_json(run_dir / "status.json", {**base, "status": "completed", "completed_utc": _utc_now(),
        "last_epoch": config.epochs, "best_loss": best_loss, "final_loss": history[-1],
        "arrays_sha256": _file_sha256(arrays_path), "metrics_file": "metrics.json"})
    return core._TrainedRun(arrays=arrays, metrics=metrics)


def _existing_or_train(*, benchmark: DailyAttentionSyntheticBenchmark, model_id: str,
                       optimization_seed: int, config: core.DailyAttentionBenchmarkConfig,
                       root: Path, config_sha256: str, checkpoint_every_epochs: int,
                       scheduled: int) -> core._TrainedRun:
    run_id = _run_id(benchmark.metadata["scenario"], model_id, optimization_seed)
    run_dir = _run_path(root, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") == "failed" and status.get("config_sha256") == config_sha256:
            message = status.get("error", {}).get("message", "recorded failed run")
            raise RecordedRunFailure(f"recorded failure retained for {run_id}: {message}")
    try:
        trained = _validate_completed_run(run_dir, run_id=run_id, config_sha256=config_sha256,
                                          epochs=config.epochs)
        print(f"[attention-resumable] reuse completed {run_id}", flush=True)
        return trained
    except ResumableDailyAttentionError:
        pass
    return _train_resumable_run(benchmark=benchmark, model_id=model_id,
        optimization_seed=optimization_seed, config=config, run_dir=run_dir,
        config_sha256=config_sha256, checkpoint_every_epochs=checkpoint_every_epochs,
        root=root, scheduled=scheduled)


def _load_for_finalization(*, root: Path, scenario: str, model_id: str, optimization_seed: int,
                           config_sha256: str, epochs: int, **_: Any) -> core._TrainedRun:
    run_id = _run_id(scenario, model_id, optimization_seed)
    status_path = _run_path(root, run_id) / "status.json"
    if not status_path.is_file():
        raise ResumableDailyAttentionError(f"missing terminal status for scheduled run: {run_id}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") == "failed":
        message = status.get("error", {}).get("message", "recorded failed run")
        raise RuntimeError(message)
    return _validate_completed_run(_run_path(root, run_id), run_id=run_id,
                                   config_sha256=config_sha256, epochs=epochs)


def run_resumable_daily_attention_benchmark(
    config: core.DailyAttentionBenchmarkConfig,
    output_dir: str | Path,
    *, checkpoint_every_epochs: int = 25,
) -> dict[str, Any]:
    """Train a schedule with atomic checkpoints, then build audited aggregate artifacts."""
    core._validate_config(config)
    _ensure_valid_interval(checkpoint_every_epochs)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_sha256 = _config_sha256(config, checkpoint_every_epochs)
    contract_path = root / ROOT_CONTRACT_FILE
    payload = _config_payload(config, checkpoint_every_epochs)
    contract = {**payload, "config_sha256": config_sha256, "created_utc": _utc_now()}
    if contract_path.exists():
        existing = json.loads(contract_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_sha256:
            raise ResumableDailyAttentionError(
                "output directory contract mismatch; refusing cross-config/device/dtype resume")
    else:
        _atomic_json(contract_path, contract)
    final_json = root / "benchmark_results.json"
    if final_json.exists():
        manifest = core.validate_daily_attention_benchmark_artifacts(root)
        _write_root_progress(root, config_sha256=config_sha256, status="completed",
                             current=None, scheduled=manifest["scheduled_run_count"])
        return manifest
    scheduled = len(config.scenarios) * len(core.MODEL_ORDER) * len(config.optimization_seeds)
    lock = _create_lock(root)
    try:
        _write_root_progress(root, config_sha256=config_sha256, status="running", current=None,
                             scheduled=scheduled)
        for scenario in config.scenarios:
            try:
                benchmark = generate_daily_attention_synthetic_benchmark(
                    scenario=scenario, n_weeks=config.n_weeks, weather_seed=config.weather_seed,
                    observation_noise_seed=config.observation_noise_seed,
                    observation_noise_std=config.observation_noise_std, gamma=config.gamma_per_day,
                    omega=config.omega_per_day, rho=config.rho,
                    observation_operator=config.observation_operator)
                validate_daily_attention_synthetic_benchmark(benchmark)
            except Exception as exc:
                for model_id in core.MODEL_ORDER:
                    for seed in config.optimization_seeds:
                        run_id = _run_id(scenario, model_id, seed)
                        run_dir = _run_path(root, run_id); run_dir.mkdir(parents=True, exist_ok=True)
                        _atomic_json(run_dir / "status.json", {
                            **_run_base(scenario=scenario, model_id=model_id, optimization_seed=seed,
                              config_sha256=config_sha256, config=config), "status": "failed",
                            "failed_utc": _utc_now(), "error": {"type": type(exc).__name__,
                            "message": str(exc), "traceback": traceback.format_exc()[-8000:]}})
                continue
            for model_id in core.MODEL_ORDER:
                for seed in config.optimization_seeds:
                    run_id = _run_id(scenario, model_id, seed)
                    try:
                        _existing_or_train(benchmark=benchmark, model_id=model_id,
                            optimization_seed=seed, config=config, root=root,
                            config_sha256=config_sha256, checkpoint_every_epochs=checkpoint_every_epochs,
                            scheduled=scheduled)
                    except RecordedRunFailure as exc:
                        print(f"[attention-resumable] retained terminal failure {run_id}: {exc}", flush=True)
                    except Exception as exc:
                        run_dir = _run_path(root, run_id); run_dir.mkdir(parents=True, exist_ok=True)
                        _atomic_json(run_dir / "status.json", {
                            **_run_base(scenario=scenario, model_id=model_id, optimization_seed=seed,
                              config_sha256=config_sha256, config=config), "status": "failed",
                            "failed_utc": _utc_now(), "error": {"type": type(exc).__name__,
                            "message": str(exc), "traceback": traceback.format_exc()[-8000:]}})
                        print(f"[attention-resumable] FAILED {run_id}: {type(exc).__name__}: {exc}", flush=True)
        def loader(*, benchmark: DailyAttentionSyntheticBenchmark, model_id: str,
                   optimization_seed: int, config: core.DailyAttentionBenchmarkConfig) -> core._TrainedRun:
            return _load_for_finalization(root=root, scenario=benchmark.metadata["scenario"],
                model_id=model_id, optimization_seed=optimization_seed, config_sha256=config_sha256,
                epochs=config.epochs)
        manifest = core._run_daily_attention_benchmark_unlocked(config, root, trainer=loader)
        _write_root_progress(root, config_sha256=config_sha256, status="completed",
                             current=None, scheduled=scheduled)
        print(f"[attention-resumable] terminal status={manifest['status']} "
              f"success={manifest['success_count']} failed={manifest['failure_count']}", flush=True)
        return manifest
    finally:
        lock.unlink(missing_ok=True)


def _parse_csv(value: str, cast: Any) -> tuple[Any, ...]:
    items = tuple(cast(item.strip()) for item in value.split(",") if item.strip())
    if not items:
        raise argparse.ArgumentTypeError("value must contain at least one item")
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenarios", type=str, default=None)
    parser.add_argument("--optimization-seeds", type=str, default=None)
    parser.add_argument("--n-weeks", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gamma-per-day", type=float, default=None)
    parser.add_argument("--omega-per-day", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--observation-operator", choices=("point_prevalence", "weekly_cumulative_infection_flow"), default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", choices=("float32", "float64"), default=None)
    parser.add_argument("--checkpoint-every-epochs", type=int, default=25)
    args = parser.parse_args(argv)
    config = core.DailyAttentionBenchmarkConfig.smoke() if args.smoke else core.DailyAttentionBenchmarkConfig()
    overrides = asdict(config)
    if args.scenarios is not None:
        overrides["scenarios"] = _parse_csv(args.scenarios, str)
    if args.optimization_seeds is not None:
        overrides["optimization_seeds"] = _parse_csv(args.optimization_seeds, int)
    for name in ("n_weeks", "epochs", "learning_rate", "gamma_per_day", "omega_per_day",
                 "rho", "observation_operator", "device", "dtype"):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    manifest = run_resumable_daily_attention_benchmark(
        core.DailyAttentionBenchmarkConfig(**overrides), args.output_dir,
        checkpoint_every_epochs=args.checkpoint_every_epochs)
    print(json.dumps({"status": manifest["status"], "scheduled": manifest["scheduled_run_count"],
        "success": manifest["success_count"], "failed": manifest["failure_count"],
        "output_dir": str(args.output_dir.resolve())}, ensure_ascii=False), flush=True)
    return 0 if manifest["failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())



