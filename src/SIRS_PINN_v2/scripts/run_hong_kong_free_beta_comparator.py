"""Run transparent free-beta(t) structural comparators for the formal Hong Kong M1 reconstruction.

The runner holds fixed the data construction, 12 x 26-week local multiple
shooting, SIRS equations, fixed rho/gamma/omega, point-prevalence observation
operator, hard RK4 solver, optimizer, and physics gates.  It replaces only the
weather-plus-calendar eta map with either: (1) a fixed-basis cubic spline eta(t),
or (2) a weekly-free, first-difference-penalised beta path.

This is a screening comparator suite.  It is not a Bayesian analysis, a forecast
experiment, or a claim that the flexible path is the true transmission rate.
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

from SIRS_PINN_v2.models.free_beta_baselines import CubicSplineRawLogitBetaNet, WeeklyRandomWalkRawLogitBetaNet
from SIRS_PINN_v2.scripts.run_hong_kong_multiple_shooting_reconstruction import (
    HongKongReconstructionRunConfig,
    _initial_state_from_first_observation,
    _metrics,
    prepare_reconstruction_run,
)
from SIRS_PINN_v2.training.multiple_shooting_reconstruction import (
    BETA_OUTPUT_CONTRACT_RAW_LOGIT,
    MultipleShootingReconstructionConfig,
    train_multiple_shooting_reconstruction,
)

STRAINS = ("H1", "H3", "B")
SCHEMA = "hong_kong_free_beta_structural_comparator/v1"


@dataclass(frozen=True)
class FreeBetaComparatorConfig:
    comparator: str
    epochs: int = 1500
    seed: int = 0
    segment_weeks: int = 26
    learning_rate: float = 1.0e-3
    patience: int | None = 350
    rho: float = 1.62
    gamma: float = 1.0 / 3.0
    omega: float = 1.0 / 180.0
    continuity_weight: float = 1.0
    spline_basis: int = 18
    beta_smoothness_weight: float = 0.0
    device: str = "cuda"

    def validate(self) -> "FreeBetaComparatorConfig":
        if self.comparator not in {"cubic_spline", "weekly_rw1"}:
            raise ValueError("comparator must be cubic_spline or weekly_rw1")
        if self.epochs <= 0 or self.segment_weeks <= 0 or self.learning_rate <= 0 or self.rho <= 0 or self.gamma <= 0 or self.omega < 0:
            raise ValueError("invalid numerical configuration")
        if self.comparator == "cubic_spline" and self.spline_basis < 4:
            raise ValueError("cubic spline needs at least four basis functions")
        if self.comparator == "cubic_spline" and self.beta_smoothness_weight != 0.0:
            raise ValueError("cubic_spline is intrinsically smooth; use beta_smoothness_weight=0")
        if self.comparator == "weekly_rw1" and self.beta_smoothness_weight <= 0:
            raise ValueError("weekly_rw1 requires a strictly positive beta_smoothness_weight")
        return self


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _r2(observed: np.ndarray, fitted: np.ndarray) -> float | None:
    denom = float(np.square(observed - observed.mean()).sum())
    return None if denom <= np.finfo(float).eps else float(1.0 - np.square(observed - fitted).sum() / denom)


def _extra_metrics(target: np.ndarray, fitted: np.ndarray, beta: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {"rate_roughness": {}, "h1_2019": {}}
    for i, strain in enumerate(STRAINS):
        path = beta[:, i]
        result["rate_roughness"][strain] = {
            "mean_squared_first_difference": float(np.mean(np.diff(path) ** 2)),
            "mean_squared_second_difference": float(np.mean(np.diff(path, n=2) ** 2)),
            "beta_min": float(path.min()),
            "beta_max": float(path.max()),
        }
    # Canonical end-of-series 2019 diagnostic: last 52 weeks and last 21 weeks.
    for label, slc in {"last_52_weeks": slice(-52, None), "last_21_weeks": slice(-21, None)}.items():
        observed, predicted = target[slc, 0], fitted[slc, 0]
        residual = predicted - observed
        result["h1_2019"][label] = {
            "rmse": float(np.sqrt(np.mean(residual ** 2))),
            "r2": _r2(observed, predicted),
            "squared_residual_fraction_of_total": float(np.square(residual).sum() / np.square(fitted[:, 0] - target[:, 0]).sum()),
        }
    return result


def _make_model(cfg: FreeBetaComparatorConfig, n_weeks: int) -> torch.nn.Module:
    if cfg.comparator == "cubic_spline":
        return CubicSplineRawLogitBetaNet(n_weeks=n_weeks, n_basis=cfg.spline_basis)
    return WeeklyRandomWalkRawLogitBetaNet(n_weeks=n_weeks)


def run(dataset_dir: str | Path, output_dir: str | Path, config: FreeBetaComparatorConfig) -> dict[str, Any]:
    cfg = config.validate()
    base_cfg = HongKongReconstructionRunConfig(
        trajectory="pre_2020", representation="weekly_mean", history_weeks=4,
        history_common_support_weeks=4, epochs=cfg.epochs, segment_weeks=cfg.segment_weeks,
        seed=cfg.seed, learning_rate=cfg.learning_rate, model_variant="weather_attention_calendar_m1",
        continuity_weight=cfg.continuity_weight, beta_smoothness_weight=0.0,
        patience=cfg.patience, rho=cfg.rho, gamma=cfg.gamma, omega=cfg.omega,
    ).validate()
    plan = prepare_reconstruction_run(dataset_dir, base_cfg)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(output_dir).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)

    try:
        environment = np.asarray(plan["_environment"], dtype=np.float64)
        target = np.asarray(plan["_target"], dtype=np.float64)
        initial = _initial_state_from_first_observation(target, rho=cfg.rho, gamma=cfg.gamma)
        torch.manual_seed(cfg.seed)
        model = _make_model(cfg, n_weeks=environment.shape[0])
        train_cfg = MultipleShootingReconstructionConfig(
            epochs=cfg.epochs, learning_rate=cfg.learning_rate, gamma=cfg.gamma, omega=cfg.omega,
            rho=cfg.rho, segment_weeks=cfg.segment_weeks, continuity_weight=cfg.continuity_weight,
            beta_smoothness_weight=cfg.beta_smoothness_weight,
            beta_output_contract=BETA_OUTPUT_CONTRACT_RAW_LOGIT,
            optimization_seed=cfg.seed, patience=cfg.patience,
        )
        config_doc = {
            "schema": SCHEMA,
            "status": "running",
            "started_at_utc": _utc(),
            "comparator_config": asdict(cfg),
            "fixed_primary_contract": {
                "trajectory": plan["trajectory"],
                "environment_sha256": plan["environment_sha256"],
                "target_sha256": plan["target_sha256"],
                "same_weather_tensor_passed_only_for_time_axis": True,
                "weather_values_used_by_comparator": False,
                "calendar_values_used_by_comparator": False,
                "sirs_equations": "independent_sirs",
                "hard_rk4": "seven_daily_substeps_per_week",
                "observation_operator": "point_prevalence",
                "multiple_shooting": "12_contiguous_26_week_segments",
                "rho_gamma_omega": {"rho": cfg.rho, "gamma": cfg.gamma, "omega": cfg.omega},
                "beta_positivity": "softplus(raw_eta)+machine_epsilon_once",
            },
            "model_metadata": model.metadata(),
            "source_files": {
                "runner": {"path": "SIRS_PINN_v2/scripts/run_hong_kong_free_beta_comparator.py", "sha256": _sha256_file(Path(__file__))},
                "model": {"path": "SIRS_PINN_v2/models/free_beta_baselines.py", "sha256": _sha256_file(Path(__file__).parents[1] / "models" / "free_beta_baselines.py")},
            },
        }
        (output / "config.json").write_text(json.dumps(config_doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        history_path = output / "history.csv"
        fieldnames: list[str] | None = None

        def on_epoch(event: Mapping[str, Any]) -> None:
            nonlocal fieldnames
            row = dict(event["history"])
            if fieldnames is None:
                fieldnames = list(row)
                with history_path.open("w", encoding="utf-8", newline="") as h:
                    csv.DictWriter(h, fieldnames=fieldnames).writeheader()
            with history_path.open("a", encoding="utf-8", newline="") as h:
                csv.DictWriter(h, fieldnames=fieldnames).writerow(row)
            epoch = int(event["epoch"])
            if epoch == 1 or epoch % 100 == 0 or epoch == cfg.epochs:
                print(f"[{cfg.comparator}] epoch={epoch}/{cfg.epochs} recon={row['loss_reconstruction']:.6g} best={float(event['best_metric']):.6g}", flush=True)

        result = train_multiple_shooting_reconstruction(
            environment, target, initial, beta_net=model, config=train_cfg, device=cfg.device,
            verbose=False, epoch_callback=on_epoch,
        )
        fitted = result.incidence.numpy()
        beta = result.betas.numpy()
        metrics = _metrics(target, fitted, result)
        metrics.update({
            "schema": SCHEMA + "/metrics_v1",
            "comparator": cfg.comparator,
            "model_metadata": result.model.metadata(),
            "extra_diagnostics": _extra_metrics(target, fitted, beta),
            "interpretation": "screening structural comparator; free fitted rate is not a true identified beta and cannot support weather attribution",
        })
        np.savez_compressed(output / "result.npz", dates=np.asarray(plan["_dates"]), observed=target, fitted=fitted, beta=beta, eta=result.model(environment=torch.as_tensor(environment, dtype=torch.float64))[0].detach().cpu().numpy(), states=result.states.numpy())
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        manifest = {"schema": SCHEMA + "/manifest_v1", "status": "completed", "completed_at_utc": _utc(), "files": {p.name: _sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return {"status": "success", "output_dir": str(output), "metrics": metrics["per_strain"]}
    except Exception as exc:
        (output / "FAILED.json").write_text(json.dumps({"schema": SCHEMA + "/failure_v1", "status": "failed", "error_type": type(exc).__name__, "error": str(exc), "failed_at_utc": _utc()}, indent=2, ensure_ascii=False), encoding="utf-8")
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="Raw_Data_Export/04_Processed_Daily_Multiscale/daily_multiscale_v2")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--comparator", choices=("cubic_spline", "weekly_rw1"), required=True)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spline-basis", type=int, default=18)
    parser.add_argument("--beta-smoothness-weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=350)
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = run(args.artifact_dir, args.output_dir, FreeBetaComparatorConfig(
        comparator=args.comparator, epochs=args.epochs, seed=args.seed, spline_basis=args.spline_basis,
        beta_smoothness_weight=args.beta_smoothness_weight, patience=args.patience,
    ))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
