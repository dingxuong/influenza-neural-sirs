"""Execute matched forcing baselines under the frozen Hong Kong Hard-RK4 contract.

This runner is intentionally separate from the M1/M2 runner.  It uses the same
validated pre-2020 data, observation operator, RK4 solver, multiple-shooting
layout, optimizer budget, checkpoint selection, and global-replay physics gate,
while replacing only the declared forcing architecture.  It is a reconstruction
comparison runner, never a forecast runner.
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

from SIRS_PINN_v2.models.matched_baseline_networks import (
    CalendarOnlyRawLogitBetaNet,
    FourierDateOnlyRawLogitBetaNet,
    UniformPoolingCalendarRawLogitBetaNet,
)
from SIRS_PINN_v2.scripts import run_hong_kong_multiple_shooting_reconstruction as core
from SIRS_PINN_v2.training.multiple_shooting_reconstruction import (
    BETA_OUTPUT_CONTRACT_RAW_LOGIT,
    MultipleShootingReconstructionConfig,
    train_multiple_shooting_reconstruction,
)

SCHEMA = "hong_kong_matched_baseline_runner/v1"
BASELINES = ("calendar_only", "uniform_pooling_calendar", "date_fourier_h6")


class MatchedBaselineRunError(RuntimeError):
    pass


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
class MatchedBaselineConfig:
    baseline_kind: str
    trajectory: str = "pre_2020"
    representation: str = "weekly_mean"
    epochs: int = 1200
    segment_weeks: int = 26
    seed: int = 0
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

    def validated_core_config(self) -> core.HongKongReconstructionRunConfig:
        if self.baseline_kind not in BASELINES:
            raise MatchedBaselineRunError(f"baseline_kind must be one of {BASELINES}")
        if self.epochs != 1200 or self.segment_weeks != 26 or self.seed != 0:
            raise MatchedBaselineRunError("formal v1 matched baselines lock epochs=1200, segment_weeks=26 and seed=0")
        if self.representation != "weekly_mean" or self.trajectory != "pre_2020":
            raise MatchedBaselineRunError("formal v1 matched baselines lock the pre-2020 weekly-mean trajectory")
        if self.beta_smoothness_weight != 0.0 or self.continuity_weight != 1.0:
            raise MatchedBaselineRunError("formal v1 matched baselines retain M1 continuity=1 and beta smoothness=0")
        candidate = core.HongKongReconstructionRunConfig(
            trajectory=self.trajectory, representation=self.representation, epochs=self.epochs,
            segment_weeks=self.segment_weeks, seed=self.seed, learning_rate=self.learning_rate,
            hidden_dim=self.hidden_dim, num_heads=self.num_heads, attention_dropout=self.attention_dropout,
            model_variant="weather_attention_calendar_m1",
            calendar_harmonic_1_max_logit_amplitude=self.calendar_harmonic_1_max_logit_amplitude,
            calendar_harmonic_2_max_logit_amplitude=self.calendar_harmonic_2_max_logit_amplitude,
            continuity_weight=self.continuity_weight, beta_smoothness_weight=self.beta_smoothness_weight,
            patience=self.patience, rho=self.rho, rho_experiment_role="primary", gamma=self.gamma,
            omega=self.omega, dynamics_variant="independent_sirs", competition_kappa=0.0,
            progress_every=self.progress_every, device="cuda",
        )
        return candidate.validate()


def _build_model(plan: Mapping[str, Any], cfg: MatchedBaselineConfig) -> torch.nn.Module:
    calendar = torch.as_tensor(plan["_calendar_basis"], dtype=torch.float64)
    amplitudes = (cfg.calendar_harmonic_1_max_logit_amplitude, cfg.calendar_harmonic_2_max_logit_amplitude)
    if cfg.baseline_kind == "calendar_only":
        return CalendarOnlyRawLogitBetaNet(calendar_basis=calendar, calendar_harmonic_amplitudes=amplitudes, seq_len=4)
    if cfg.baseline_kind == "uniform_pooling_calendar":
        return UniformPoolingCalendarRawLogitBetaNet(
            input_dim=int(plan["input_shape"][-1]), hidden_dim=cfg.hidden_dim, seq_len=4,
            num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout,
            calendar_basis=calendar, calendar_harmonic_amplitudes=amplitudes,
        )
    if cfg.baseline_kind == "date_fourier_h6":
        dates = np.asarray(plan["_dates"], dtype="datetime64[D]").astype("int64").astype(np.float64)
        return FourierDateOnlyRawLogitBetaNet(dates=torch.as_tensor(dates, dtype=torch.float64), n_harmonics=6, seq_len=4)
    raise AssertionError("validated baseline kind fell through")


def _baseline_metadata(model: torch.nn.Module, cfg: MatchedBaselineConfig) -> dict[str, Any]:
    metadata = core._beta_parameterization_metadata(model)
    metadata.update({
        "baseline_kind": cfg.baseline_kind,
        "comparison_role": "matched_forcing_architecture_comparator",
        "selection_policy": "report every predeclared baseline; do not choose a comparator by in-sample loss",
        "attention_interpretation": getattr(model, "lag_weight_semantics", "not_applicable"),
    })
    return metadata


def _checkpoint_payload(plan: Mapping[str, Any], core_cfg: core.HongKongReconstructionRunConfig, cfg: MatchedBaselineConfig, model: torch.nn.Module, initial_logits: torch.Tensor, internal_logits: torch.Tensor, epoch: int, metric: float) -> dict[str, Any]:
    payload = core._checkpoint_payload(
        plan=plan, config=core_cfg, model=model, initial_logits=initial_logits,
        internal_logits=internal_logits, epoch=epoch, best_metric=metric,
    )
    payload["schema"] = "hong_kong_matched_baseline_checkpoint/v1"
    payload["matched_baseline_config"] = asdict(cfg)
    payload["baseline_metadata"] = _baseline_metadata(model, cfg)
    return payload


def run_matched_baseline(dataset_dir: str | Path, output_dir: str | Path, cfg: MatchedBaselineConfig, *, dry_run: bool = False) -> dict[str, Any]:
    core_cfg = cfg.validated_core_config()
    plan = core.prepare_reconstruction_run(dataset_dir, core_cfg)
    cuda = core._require_cuda()
    public_plan = {key: value for key, value in plan.items() if not key.startswith("_")}
    model = _build_model(plan, cfg)
    metadata = _baseline_metadata(model, cfg)
    if dry_run:
        return {"status": "dry_run_validated", "cuda": cuda, "baseline_metadata": metadata, "plan": public_plan}
    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise MatchedBaselineRunError(f"refusing to overwrite existing output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        source_root = Path(__file__).resolve().parents[1]
        code_hashes = dict(plan["code_file_sha256"])
        code_hashes.update({
            "matched_baseline_runner": _sha256(Path(__file__).resolve()),
            "matched_baseline_networks": _sha256(source_root / "models" / "matched_baseline_networks.py"),
        })
        _write_json(output / "config.json", {
            "schema": SCHEMA, "status": "running", "started_at_utc": _utc(),
            "estimand": core.ESTIMAND, "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "matched_baseline_config": asdict(cfg), "baseline_metadata": metadata,
            "cuda": cuda, "rho_fixed": cfg.rho, "gamma_per_day": cfg.gamma, "omega_per_day": cfg.omega,
            "dynamics_variant": "independent_sirs", "no_policy_gap_bridge": True,
            "initial_state_strategy": "learnable_feasible_state_all_segments_initialized_from_first_observed_week_only_no_boundary_outcomes",
            "code_file_sha256": code_hashes, **public_plan,
        })
        _write_json(output / "manifest.json", {"schema": "hong_kong_matched_baseline_manifest/v1", "status": "running", "created_at_utc": _utc(), "estimand": core.ESTIMAND, "baseline_kind": cfg.baseline_kind})
        torch.manual_seed(cfg.seed)
        initial = core._initial_state_from_first_observation(np.asarray(plan["_target"], dtype=np.float64), rho=cfg.rho, gamma=cfg.gamma)
        train_cfg = MultipleShootingReconstructionConfig(
            epochs=cfg.epochs, learning_rate=cfg.learning_rate, hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads, attention_dropout=cfg.attention_dropout, gamma=cfg.gamma,
            omega=cfg.omega, dynamics_variant="independent_sirs", competition_kappa=0.0, rho=cfg.rho,
            segment_weeks=cfg.segment_weeks, continuity_weight=cfg.continuity_weight,
            beta_smoothness_weight=cfg.beta_smoothness_weight, beta_output_contract=BETA_OUTPUT_CONTRACT_RAW_LOGIT,
            optimization_seed=cfg.seed, patience=cfg.patience,
        )
        history = output / "history.csv"
        fields: list[str] | None = None
        def callback(event: Mapping[str, Any]) -> None:
            nonlocal fields
            row = dict(event["history"])
            if fields is None:
                fields = list(row)
                with history.open("w", newline="", encoding="utf-8") as handle:
                    csv.DictWriter(handle, fieldnames=fields).writeheader()
            with history.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=fields).writerow(row)
            if bool(event["is_new_best"]):
                checkpoint = dict(event["checkpoint"])
                core._atomic_torch_save(_checkpoint_payload(plan, core_cfg, cfg, model, checkpoint["initial_logits"], checkpoint["internal_logits"], int(event["best_epoch"]), float(event["best_metric"])), output / "checkpoint.pt")
            if int(event["epoch"]) == 1 or int(event["epoch"]) % cfg.progress_every == 0 or int(event["epoch"]) == cfg.epochs:
                print(f"[matched-baseline:{cfg.baseline_kind}] epoch={int(event['epoch'])}/{cfg.epochs} loss={row['loss_reconstruction']:.6g} best={float(event['best_metric']):.6g}", flush=True)
        result = train_multiple_shooting_reconstruction(np.asarray(plan["_environment"], dtype=np.float64), np.asarray(plan["_target"], dtype=np.float64), initial, beta_net=model, config=train_cfg, device="cuda", verbose=False, epoch_callback=callback)
        core._atomic_torch_save(_checkpoint_payload(plan, core_cfg, cfg, result.model, result.initial_state_logits, result.internal_state_logits, result.best_epoch, result.best_metric), output / "checkpoint.pt")
        core._write_trajectory(output / "trajectory.csv", plan, result, cfg.segment_weeks)
        core._write_beta_attention(output, plan, result)
        metrics = core._metrics(np.asarray(plan["_target"], dtype=np.float64), result.incidence.numpy(), result)
        metrics["matched_baseline_metadata"] = metadata
        core._write_json(output / "reconstruction_metrics.json", metrics)
        single = core._write_single_shooting_diagnostic(output, plan, result)
        core._write_json(output / "interpretation_handoff.json", {
            "schema": "hong_kong_matched_baseline_interpretation_handoff/v1", "baseline_kind": cfg.baseline_kind,
            "causal_claim_authorized": False, "forecast_claim_authorized": False,
            "allowed_interpretation": "matched in-sample forcing-architecture comparison only; not causal attribution or parameter identification",
            "lag_weight_semantics": getattr(model, "lag_weight_semantics", "not_applicable"),
            "artifacts": core._artifact_inventory(output, ["checkpoint.pt", "trajectory.csv", "beta_attention.npz", "beta_attention.csv", "reconstruction_metrics.json", "single_shooting_diagnostic.json", single]),
        })
        names = ["config.json", "manifest.json", "history.csv", "trajectory.csv", "beta_attention.npz", "beta_attention.csv", "reconstruction_metrics.json", "single_shooting_diagnostic.json", "single_shooting_diagnostic.npz", "interpretation_handoff.json", "checkpoint.pt"]
        _write_json(output / "manifest.json", {"schema": "hong_kong_matched_baseline_manifest/v1", "status": "completed", "completed_at_utc": _utc(), "estimand": core.ESTIMAND, "baseline_kind": cfg.baseline_kind, "dataset_identity_sha256": plan["dataset_identity_sha256"], "representation_contract_sha256": plan["representation_contract"]["contract_sha256"]})
        _write_json(output / "_SUCCESS.json", {"schema": "hong_kong_matched_baseline_success/v1", "status": "success", "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": core._artifact_inventory(output, names)})
        return {"status": "success", "output_dir": str(output), "best_epoch": result.best_epoch, "best_metric": result.best_metric}
    except Exception as exc:
        _write_json(output / "_FAILED.json", {"schema": "hong_kong_matched_baseline_failure/v1", "status": "failed", "failed_at_utc": _utc(), "error_type": type(exc).__name__, "error": str(exc)})
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="Raw_Data_Export/04_Processed_Daily_Multiscale/daily_multiscale_v2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline-kind", choices=BASELINES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    cfg = MatchedBaselineConfig(baseline_kind=args.baseline_kind)
    result = run_matched_baseline(args.artifact_dir, args.output_dir, cfg, dry_run=args.dry_run)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
