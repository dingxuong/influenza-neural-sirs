"""Formal weather-information and capacity-control experiments.

Each invocation runs one predeclared variant and one numerical seed under the
same Hong Kong Hard--RK4 reconstruction contract.  The variants are:

* primary_weather: real weather-aligned H-WM input;
* random_weather_permutation: chronological weekly weather tokens permuted
  before the four-week lag windows are rebuilt;
* block_permuted_weather: contiguous weekly weather-token blocks permuted
  before the four-week lag windows are rebuilt;
* parameter_matched_calendar: the primary network capacity fed only calendar
  tokens, with observed weather disconnected from its forward pass;
* low_dimensional_weather: a linear four-week weather map plus the bounded
  calendar term.

This is an in-sample information/capacity control, not a causal or forecast
experiment.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from SIRS_PINN_v2.models.networks import IndependentStrainCalendarRawLogitBetaNet
from SIRS_PINN_v2.models.weather_capacity_control_networks import (
    LowDimensionalWeatherRawLogitBetaNet,
    ParameterMatchedCalendarRawLogitBetaNet,
)
from SIRS_PINN_v2.scripts import run_hong_kong_multiple_shooting_reconstruction as core
from SIRS_PINN_v2.training.multiple_shooting_reconstruction import (
    BETA_OUTPUT_CONTRACT_RAW_LOGIT,
    MultipleShootingReconstructionConfig,
    train_multiple_shooting_reconstruction,
)

SCHEMA = "hong_kong_weather_capacity_control_runner/v2"
VARIANTS = (
    "primary_weather",
    "random_weather_permutation",
    "block_permuted_weather",
    "parameter_matched_calendar",
    "low_dimensional_weather",
)


class WeatherControlRunError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _jsonable(value: Any) -> Any:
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
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class WeatherControlConfig:
    variant: str
    trajectory: str = "pre_2020"
    representation: str = "weekly_mean"
    epochs: int = 1200
    segment_weeks: int = 26
    seed: int = 0
    permutation_seed: int = 20260905
    block_weeks: int = 4
    learning_rate: float = 1.0e-3
    hidden_dim: int = 64
    num_heads: int = 1
    attention_dropout: float = 0.0
    calendar_harmonic_1_max_logit_amplitude: float = 0.45
    calendar_harmonic_2_max_logit_amplitude: float = 0.25
    continuity_weight: float = 1.0
    beta_smoothness_weight: float = 0.0
    patience: int | None = 350
    rho: float = 1.62
    gamma: float = 1.0 / 3.0
    omega: float = 1.0 / 180.0
    progress_every: int = 100

    def validate(self) -> "WeatherControlConfig":
        if self.variant not in VARIANTS:
            raise WeatherControlRunError(f"variant must be one of {VARIANTS}")
        if self.trajectory != "pre_2020" or self.representation != "weekly_mean":
            raise WeatherControlRunError("formal weather controls lock the pre-2020 weekly-mean trajectory")
        if self.segment_weeks <= 0 or self.epochs <= 0 or self.seed < 0:
            raise WeatherControlRunError("epochs, segment_weeks and seed must be valid positive/non-negative values")
        if self.block_weeks <= 0:
            raise WeatherControlRunError("block_weeks must be positive")
        if self.hidden_dim <= 0 or self.hidden_dim % self.num_heads:
            raise WeatherControlRunError("hidden_dim must be positive and divisible by num_heads")
        if self.continuity_weight != 1.0 or self.beta_smoothness_weight != 0.0:
            raise WeatherControlRunError("formal weather controls lock continuity=1 and beta smoothness=0")
        return self


def _rebuild_lag_windows(weekly_tokens: np.ndarray, n_outcome_weeks: int) -> np.ndarray:
    """Build [lag-4, lag-3, lag-2, lag-1] windows from chronological tokens."""
    tokens = np.asarray(weekly_tokens, dtype=np.float64)
    if tokens.ndim != 2 or tokens.shape[1] != 7:
        raise WeatherControlRunError(
            f"weekly weather tokens must have shape (L, 7), got {tokens.shape}"
        )
    expected = int(n_outcome_weeks) + 3
    if tokens.shape[0] != expected:
        raise WeatherControlRunError(
            f"four-week history requires {expected} weekly tokens for "
            f"{n_outcome_weeks} outcome weeks, got {tokens.shape[0]}"
        )
    windows = np.stack(
        [tokens[index:index + 4] for index in range(int(n_outcome_weeks))],
        axis=0,
    )
    if windows.shape != (int(n_outcome_weeks), 4, 7) or not np.isfinite(windows).all():
        raise WeatherControlRunError("rebuilt lag windows are invalid or non-finite")
    return np.asarray(windows, dtype=np.float64)


def _extract_chronological_weekly_tokens(environment: np.ndarray) -> np.ndarray:
    """Recover the unique chronological weekly tokens from canonical lag windows."""
    canonical = np.asarray(environment, dtype=np.float64)
    if canonical.ndim != 3 or canonical.shape[1:] != (4, 7):
        raise WeatherControlRunError(
            f"canonical weekly-mean environment must have shape (T, 4, 7), got {canonical.shape}"
        )
    if not np.isfinite(canonical).all():
        raise WeatherControlRunError("canonical environment contains non-finite values")
    # Consecutive outcome weeks share three lag tokens.  This reconstructs the
    # unique chronological token sequence without consulting the target array.
    overlap_error = 0.0
    if canonical.shape[0] > 1:
        overlap_error = float(
            np.max(np.abs(canonical[1:, :3, :] - canonical[:-1, 1:, :]))
        )
    if overlap_error != 0.0:
        raise WeatherControlRunError(
            f"canonical lag windows are not consecutive; maximum overlap error={overlap_error:g}"
        )
    tokens = np.concatenate((canonical[0], canonical[1:, 3, :]), axis=0)
    rebuilt = _rebuild_lag_windows(tokens, canonical.shape[0])
    if not np.array_equal(rebuilt, canonical):
        raise WeatherControlRunError(
            "chronological token extraction failed the identity reconstruction check"
        )
    return np.asarray(tokens, dtype=np.float64)


def _permutation(
    environment: np.ndarray,
    cfg: WeatherControlConfig,
    *,
    outcome_dates: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    canonical = np.asarray(environment, dtype=np.float64)
    n_outcomes = int(canonical.shape[0])
    weekly_tokens = _extract_chronological_weekly_tokens(canonical)
    n_tokens = int(weekly_tokens.shape[0])
    rng = np.random.default_rng(cfg.permutation_seed)
    if cfg.variant == "random_weather_permutation":
        order = rng.permutation(n_tokens).astype(np.int64, copy=False)
        method = "chronological_weekly_token_permutation"
    elif cfg.variant == "block_permuted_weather":
        starts = list(range(0, n_tokens, cfg.block_weeks))
        blocks = [
            np.arange(start, min(start + cfg.block_weeks, n_tokens), dtype=np.int64)
            for start in starts
        ]
        permuted_blocks = rng.permutation(len(blocks))
        order = np.concatenate(
            [blocks[int(index)] for index in permuted_blocks], axis=0
        ).astype(np.int64, copy=False)
        method = "chronological_weekly_token_block_permutation"
    else:
        order = np.arange(n_tokens, dtype=np.int64)
        method = "identity_chronological_weekly_tokens"
    if order.shape != (n_tokens,) or sorted(order.tolist()) != list(range(n_tokens)):
        raise WeatherControlRunError("weather token permutation is not a bijection")
    used_tokens = np.asarray(weekly_tokens[order], dtype=np.float64)
    transformed = _rebuild_lag_windows(used_tokens, n_outcomes)
    if cfg.variant not in {"random_weather_permutation", "block_permuted_weather"}:
        if not np.array_equal(transformed, canonical):
            raise WeatherControlRunError("identity weather control changed the canonical lag tensor")

    token_dates: list[str] = []
    if outcome_dates is not None:
        dates = np.asarray(outcome_dates, dtype="datetime64[D]")
        if dates.shape != (n_outcomes,):
            raise WeatherControlRunError("outcome_dates shape does not match the environment")
        if n_outcomes > 1 and not np.all(np.diff(dates).astype("timedelta64[D]") == np.timedelta64(7, "D")):
            raise WeatherControlRunError("outcome dates are not consecutive weekly dates")
        start = dates[0] - np.timedelta64(28, "D")
        token_dates = [
            np.datetime_as_string(start + np.timedelta64(7 * index, "D"), unit="D")
            for index in range(n_tokens)
        ]

    metadata = {
        "method": method,
        "permutation_unit": "chronological_weekly_weather_token",
        "lag_reconstruction": "permute weekly tokens first, then rebuild [lag_4, lag_3, lag_2, lag_1] windows",
        "permutation_seed": int(cfg.permutation_seed),
        "block_weeks": int(cfg.block_weeks),
        "n_outcome_weeks": n_outcomes,
        "n_weekly_tokens": n_tokens,
        "lag_order": [4, 3, 2, 1],
        "token_dates": token_dates,
        "order_sha256": _sha256_bytes(np.ascontiguousarray(order).tobytes()),
        "original_weekly_tokens_sha256": _sha256_bytes(np.ascontiguousarray(weekly_tokens).tobytes()),
        "used_weekly_tokens_sha256": _sha256_bytes(np.ascontiguousarray(used_tokens).tobytes()),
        "original_environment_sha256": _sha256_bytes(np.ascontiguousarray(canonical).tobytes()),
        "used_environment_sha256": _sha256_bytes(np.ascontiguousarray(transformed).tobytes()),
        "interpretation": "temporal-alignment control; not a causal permutation test",
    }
    return transformed, metadata


def _build_model(plan: Mapping[str, Any], cfg: WeatherControlConfig) -> torch.nn.Module:
    calendar = torch.as_tensor(plan["_calendar_basis"], dtype=torch.float64)
    common = {
        "input_dim": int(plan["input_shape"][-1]),
        "hidden_dim": cfg.hidden_dim,
        "seq_len": int(plan["input_shape"][-2]),
        "num_heads": cfg.num_heads,
        "attention_dropout": cfg.attention_dropout,
    }
    amplitudes = (cfg.calendar_harmonic_1_max_logit_amplitude, cfg.calendar_harmonic_2_max_logit_amplitude)
    if cfg.variant in {"primary_weather", "random_weather_permutation", "block_permuted_weather"}:
        return IndependentStrainCalendarRawLogitBetaNet(
            **common, calendar_basis=calendar, calendar_harmonic_amplitudes=amplitudes
        )
    if cfg.variant == "parameter_matched_calendar":
        return ParameterMatchedCalendarRawLogitBetaNet(
            **common, calendar_basis=calendar, calendar_harmonic_amplitudes=amplitudes
        )
    if cfg.variant == "low_dimensional_weather":
        return LowDimensionalWeatherRawLogitBetaNet(
            **common, calendar_basis=calendar, calendar_harmonic_amplitudes=amplitudes
        )
    raise AssertionError("validated variant fell through")


def _parameter_count(model: torch.nn.Module) -> dict[str, int]:
    return {
        "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "all_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }


def _model_metadata(model: torch.nn.Module, cfg: WeatherControlConfig, permutation: Mapping[str, Any]) -> dict[str, Any]:
    metadata = core._beta_parameterization_metadata(model)
    metadata.update({
        "variant": cfg.variant,
        "comparison_role": "weather_information_and_function_space_capacity_control",
        "parameter_count": _parameter_count(model),
        "attention_interpretation": getattr(model, "lag_weight_semantics", "not_applicable"),
        "permutation": dict(permutation),
        "causal_claim_authorized": False,
        "forecast_claim_authorized": False,
    })
    return metadata


def _checkpoint_payload(plan: Mapping[str, Any], core_cfg: core.HongKongReconstructionRunConfig,
                        cfg: WeatherControlConfig, model: torch.nn.Module,
                        initial_logits: torch.Tensor, internal_logits: torch.Tensor,
                        epoch: int, metric: float, metadata: Mapping[str, Any]) -> dict[str, Any]:
    payload = core._checkpoint_payload(
        plan=plan, config=core_cfg, model=model, initial_logits=initial_logits,
        internal_logits=internal_logits, epoch=epoch, best_metric=metric,
    )
    payload["schema"] = "hong_kong_weather_capacity_control_checkpoint/v1"
    payload["weather_control_config"] = asdict(cfg)
    payload["weather_control_metadata"] = dict(metadata)
    return payload


def _capacity_code_paths() -> dict[str, Path]:
    source_root = Path(__file__).resolve().parents[1]
    paths = dict(core._code_file_paths())
    paths.update({
        "weather_capacity_control_runner": Path(__file__).resolve(),
        "weather_capacity_control_networks": source_root / "models" / "weather_capacity_control_networks.py",
        "matched_baseline_networks": source_root / "models" / "matched_baseline_networks.py",
    })
    return paths


def _write_capacity_code_snapshot(directory: Path, expected_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Persist every core and capacity-control source file used by a run."""
    package_root = Path(__file__).resolve().parents[2]
    snapshot_root = directory / "source_snapshot"
    snapshot_root.mkdir(parents=False, exist_ok=False)
    files: dict[str, dict[str, Any]] = {}
    for component, source in _capacity_code_paths().items():
        source_hash = _sha256(source)
        expected = str(expected_hashes.get(component, ""))
        if source_hash != expected:
            raise WeatherControlRunError(
                f"source changed after run plan preparation for {component}: {source_hash} != {expected}"
            )
        relative = source.resolve().relative_to(package_root).as_posix()
        destination = snapshot_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        destination.write_bytes(payload)
        copied_hash = _sha256(destination)
        if copied_hash != source_hash:
            raise WeatherControlRunError(f"source snapshot checksum mismatch for {component}")
        files[component] = {
            "relative_path": f"source_snapshot/{relative}",
            "sha256": copied_hash,
            "size_bytes": len(payload),
        }
    manifest = {
        "schema": "hong_kong_weather_capacity_control_source_snapshot/v1",
        "snapshot_role": "byte_for_byte_run_critical_source_snapshot_core_and_capacity_controls",
        "files": files,
    }
    _write_json(directory / "source_snapshot_manifest.json", manifest)
    return manifest

def _merged_hashes() -> dict[str, str]:
    hashes = core._code_file_hashes()
    source_root = Path(__file__).resolve().parents[1]
    hashes.update({
        "weather_capacity_control_runner": _sha256(Path(__file__).resolve()),
        "weather_capacity_control_networks": _sha256(source_root / "models" / "weather_capacity_control_networks.py"),
        "matched_baseline_networks": _sha256(source_root / "models" / "matched_baseline_networks.py"),
    })
    return hashes


def run_weather_control(dataset_dir: str | Path, output_dir: str | Path,
                        cfg: WeatherControlConfig, *, dry_run: bool = False) -> dict[str, Any]:
    cfg = cfg.validate()
    core_cfg = core.HongKongReconstructionRunConfig(
        trajectory=cfg.trajectory, representation=cfg.representation, epochs=cfg.epochs,
        segment_weeks=cfg.segment_weeks, seed=cfg.seed, learning_rate=cfg.learning_rate,
        hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout,
        model_variant="weather_attention_calendar_m1",
        calendar_harmonic_1_max_logit_amplitude=cfg.calendar_harmonic_1_max_logit_amplitude,
        calendar_harmonic_2_max_logit_amplitude=cfg.calendar_harmonic_2_max_logit_amplitude,
        continuity_weight=cfg.continuity_weight, beta_smoothness_weight=cfg.beta_smoothness_weight,
        patience=cfg.patience, rho=cfg.rho, rho_experiment_role="primary", gamma=cfg.gamma,
        omega=cfg.omega, dynamics_variant="independent_sirs", competition_kappa=0.0,
        progress_every=cfg.progress_every, device="cuda",
    ).validate()
    plan = core.prepare_reconstruction_run(dataset_dir, core_cfg)
    cuda = core._require_cuda()
    raw_environment = np.asarray(plan["_environment"], dtype=np.float64)
    used_environment, permutation = _permutation(
        raw_environment,
        cfg,
        outcome_dates=np.asarray(plan["_dates"], dtype="datetime64[D]"),
    )
    if cfg.variant == "parameter_matched_calendar":
        permutation = {
            **permutation,
            "method": "calendar_only_forward_input_weather_disconnected",
            "used_environment_sha256": _sha256_bytes(np.ascontiguousarray(raw_environment).tobytes()),
        }
    torch.manual_seed(cfg.seed)
    model = _build_model(plan, cfg)
    metadata = _model_metadata(model, cfg, permutation)
    metadata["raw_environment_sha256"] = _sha256_bytes(np.ascontiguousarray(raw_environment).tobytes())
    metadata["used_environment_sha256"] = _sha256_bytes(np.ascontiguousarray(used_environment).tobytes())
    if dry_run:
        return {
            "status": "dry_run_validated", "cuda": cuda, "metadata": metadata,
            "raw_environment_shape": list(raw_environment.shape), "parameter_count": _parameter_count(model),
            "plan": {key: value for key, value in plan.items() if not key.startswith("_")},
        }
    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise WeatherControlRunError(f"refusing to overwrite existing output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        public_plan = {key: value for key, value in plan.items() if not key.startswith("_")}
        code_hashes = _merged_hashes()
        source_snapshot = _write_capacity_code_snapshot(output, code_hashes)
        config_document = {
            "schema": SCHEMA, "status": "running", "started_at_utc": _utc(),
            "runner_config": asdict(cfg), "weather_control_metadata": metadata,
            "source_snapshot": source_snapshot, "code_file_sha256": code_hashes,
            "cuda": cuda, "estimand": core.ESTIMAND,
            "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "rho_fixed": cfg.rho, "gamma_per_day": cfg.gamma, "omega_per_day": cfg.omega,
            "dynamics_variant": "independent_sirs", "no_policy_gap_bridge": True,
            "raw_environment_sha256": metadata["raw_environment_sha256"],
            "used_environment_sha256": metadata["used_environment_sha256"],
            "parameter_count": _parameter_count(model),
            **public_plan,
        }
        _write_json(output / "config.json", config_document)
        _write_json(output / "manifest.json", {
            "schema": "hong_kong_weather_capacity_control_manifest/v1", "status": "running",
            "created_at_utc": _utc(), "variant": cfg.variant, "seed": cfg.seed,
            "dataset_identity_sha256": plan["dataset_identity_sha256"],
        })
        initial = core._initial_state_from_first_observation(np.asarray(plan["_target"], dtype=np.float64), rho=cfg.rho, gamma=cfg.gamma)
        train_cfg = MultipleShootingReconstructionConfig(
            epochs=cfg.epochs, learning_rate=cfg.learning_rate, hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout, gamma=cfg.gamma,
            omega=cfg.omega, dynamics_variant="independent_sirs", competition_kappa=0.0, rho=cfg.rho,
            segment_weeks=cfg.segment_weeks, continuity_weight=cfg.continuity_weight,
            beta_smoothness_weight=cfg.beta_smoothness_weight,
            beta_output_contract=BETA_OUTPUT_CONTRACT_RAW_LOGIT, optimization_seed=cfg.seed,
            patience=cfg.patience,
        )
        history_path = output / "history.csv"
        history_fields: list[str] | None = None

        def callback(event: Mapping[str, Any]) -> None:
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
                core._atomic_torch_save(
                    _checkpoint_payload(plan, core_cfg, cfg, model, checkpoint["initial_logits"], checkpoint["internal_logits"], int(event["best_epoch"]), float(event["best_metric"]), metadata),
                    output / "checkpoint.pt",
                )
            if int(event["epoch"]) == 1 or int(event["epoch"]) % cfg.progress_every == 0 or int(event["epoch"]) == cfg.epochs:
                print(f"[weather-control:{cfg.variant}:seed{cfg.seed}] epoch={int(event['epoch'])}/{cfg.epochs} loss={row['loss_reconstruction']:.6g} best={float(event['best_metric']):.6g}", flush=True)

        result = train_multiple_shooting_reconstruction(
            used_environment, np.asarray(plan["_target"], dtype=np.float64), initial,
            beta_net=model, config=train_cfg, device="cuda", verbose=False, epoch_callback=callback,
        )
        core._atomic_torch_save(
            _checkpoint_payload(plan, core_cfg, cfg, result.model, result.initial_state_logits, result.internal_state_logits, result.best_epoch, result.best_metric, metadata),
            output / "checkpoint.pt",
        )
        core._write_trajectory(output / "trajectory.csv", plan, result, cfg.segment_weeks)
        # The beta replay helper must use the same transformed environment that
        # entered optimization.  A temporary plan avoids writing the original
        # weather into a permuted-control beta artifact.
        used_plan = dict(plan)
        used_plan["_environment"] = used_environment.tolist()
        core._write_beta_attention(output, used_plan, result)
        metrics = core._metrics(np.asarray(plan["_target"], dtype=np.float64), result.incidence.numpy(), result)
        metrics["weather_control_metadata"] = metadata
        metrics["parameter_count"] = _parameter_count(result.model)
        core._write_json(output / "reconstruction_metrics.json", metrics)
        single = core._write_single_shooting_diagnostic(output, plan, result)
        core._write_json(output / "interpretation_handoff.json", {
            "schema": "hong_kong_weather_capacity_control_interpretation_handoff/v1",
            "variant": cfg.variant, "causal_claim_authorized": False, "forecast_claim_authorized": False,
            "allowed_interpretation": "in-sample weather-information, temporal-alignment and function-space-capacity control under the declared reconstruction contract; not causal attribution, forecasting or structural identifiability",
            "weather_control_metadata": metadata,
            "artifacts": core._artifact_inventory(output, ["checkpoint.pt", "trajectory.csv", "beta_attention.npz", "beta_attention.csv", "reconstruction_metrics.json", "single_shooting_diagnostic.json", single]),
        })
        names = ["config.json", "manifest.json", "history.csv", "trajectory.csv", "beta_attention.npz", "beta_attention.csv", "reconstruction_metrics.json", "single_shooting_diagnostic.json", "single_shooting_diagnostic.npz", "interpretation_handoff.json", "checkpoint.pt"]
        _write_json(output / "manifest.json", {
            "schema": "hong_kong_weather_capacity_control_manifest/v1", "status": "completed", "completed_at_utc": _utc(),
            "variant": cfg.variant, "seed": cfg.seed, "dataset_identity_sha256": plan["dataset_identity_sha256"],
            "used_environment_sha256": metadata["used_environment_sha256"],
        })
        _write_json(output / "_SUCCESS.json", {"schema": "hong_kong_weather_capacity_control_success/v1", "status": "success", "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": core._artifact_inventory(output, names)})
        return {"status": "success", "output_dir": str(output), "variant": cfg.variant, "seed": cfg.seed, "best_epoch": result.best_epoch, "best_metric": result.best_metric, "parameter_count": _parameter_count(result.model)}
    except Exception as exc:
        _write_json(output / "_FAILED.json", {"schema": "hong_kong_weather_capacity_control_failure/v1", "status": "failed", "failed_at_utc": _utc(), "error_type": type(exc).__name__, "error": str(exc)})
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="data/daily_multiscale_v2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--permutation-seed", type=int, default=20260905)
    parser.add_argument("--block-weeks", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    cfg = WeatherControlConfig(
        variant=args.variant, epochs=args.epochs, seed=args.seed,
        permutation_seed=args.permutation_seed, block_weeks=args.block_weeks,
    )
    result = run_weather_control(args.artifact_dir, args.output_dir, cfg, dry_run=args.dry_run)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


