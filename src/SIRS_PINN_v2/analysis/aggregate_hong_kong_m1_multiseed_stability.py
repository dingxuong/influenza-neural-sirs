"""Aggregate the formal five-seed Hong Kong pre-2020 M1 stability experiment.

The aggregation deliberately treats seed 0 as the immutable published primary run
and seeds 1--4 as independent retrains under the same data, observation, multiple-
shooting, physical-gate, and optimization contracts.  It reports reconstruction
and global-single-shooting metrics separately; the latter is a closure diagnostic,
not a test-set score.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAINS = ("H1", "H3", "B")
COLORS = {"H1": "#4C72B0", "H3": "#DD8452", "B": "#55A868"}


@dataclass(frozen=True)
class RunSpec:
    seed: int
    directory: Path
    role: str


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _r2(observed: np.ndarray, fitted: np.ndarray) -> float:
    observed = np.asarray(observed, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    ss_res = float(np.sum((observed - fitted) ** 2))
    ss_tot = float(np.sum((observed - float(np.mean(observed))) ** 2))
    return float("nan") if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot


def _rmse(observed: np.ndarray, fitted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(observed) - np.asarray(fitted)) ** 2)))


def _validate_run(spec: RunSpec) -> None:
    required = [
        spec.directory / "_SUCCESS.json",
        spec.directory / "config.json",
        spec.directory / "reconstruction_metrics.json",
        spec.directory / "trajectory.csv",
        spec.directory / "single_shooting_diagnostic.npz",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"run seed {spec.seed} is incomplete; missing {missing}")
    success = _load_json(spec.directory / "_SUCCESS.json")
    if success.get("status") != "success":
        raise RuntimeError(f"run seed {spec.seed} does not carry a success receipt")


def _specs(root: Path, seed0: Path) -> list[RunSpec]:
    candidates = [
        RunSpec(0, seed0, "primary_reference"),
        RunSpec(1, root / "seed1_complete_v3", "independent_retrain"),
        RunSpec(2, root / "seed2_complete_v3", "independent_retrain"),
        RunSpec(3, root / "seed3_complete_v3", "independent_retrain"),
        RunSpec(4, root / "seed4_complete_v3", "independent_retrain"),
    ]
    for spec in candidates:
        _validate_run(spec)
    return candidates


def _contract_signature(config: dict[str, Any]) -> dict[str, Any]:
    rc = config["runner_config"]
    return {
        "trajectory": rc["trajectory"],
        "representation": rc["representation"],
        "epochs": rc["epochs"],
        "segment_weeks": rc["segment_weeks"],
        "learning_rate": rc["learning_rate"],
        "hidden_dim": rc["hidden_dim"],
        "num_heads": rc["num_heads"],
        "attention_dropout": rc["attention_dropout"],
        "model_variant": rc["model_variant"],
        "calendar_harmonic_1_max_logit_amplitude": rc["calendar_harmonic_1_max_logit_amplitude"],
        "calendar_harmonic_2_max_logit_amplitude": rc["calendar_harmonic_2_max_logit_amplitude"],
        "continuity_weight": rc["continuity_weight"],
        "beta_smoothness_weight": rc["beta_smoothness_weight"],
        "patience": rc["patience"],
        "rho": rc["rho"],
        "dtype": config["cuda"]["dtype"],
        "dataset_identity_sha256": config["dataset_identity_sha256"],
        "representation_contract_sha256": config["representation_contract"]["contract_sha256"],
        "beta_output_contract": config["beta_parameterization"]["beta_output_contract"],
    }


def _read_run(spec: RunSpec) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    config = _load_json(spec.directory / "config.json")
    metrics = _load_json(spec.directory / "reconstruction_metrics.json")
    trajectory = pd.read_csv(spec.directory / "trajectory.csv", parse_dates=["date"])
    with np.load(spec.directory / "single_shooting_diagnostic.npz") as raw:
        observed_global = np.asarray(raw["observed_incidence"], dtype=float)
        fitted_global = np.asarray(raw["fitted_incidence"], dtype=float)

    rows: list[dict[str, Any]] = []
    for index, strain in enumerate(STRAINS):
        observed = trajectory[f"observed_{strain}"].to_numpy(float)
        fitted = trajectory[f"fitted_{strain}"].to_numpy(float)
        h1_2019 = trajectory[trajectory["date"].dt.year == 2019] if strain == "H1" else None
        rows.append({
            "seed": spec.seed,
            "run_role": spec.role,
            "run_directory": str(spec.directory),
            "strain": strain,
            "segmented_r2": float(metrics["per_strain"][strain]["r2"]),
            "segmented_rmse": float(metrics["per_strain"][strain]["rmse"]),
            "segmented_mae": float(metrics["per_strain"][strain]["mae"]),
            "global_replay_r2": _r2(observed_global[:, index], fitted_global[:, index]),
            "global_replay_rmse": _rmse(observed_global[:, index], fitted_global[:, index]),
            "best_epoch": int(metrics["best_epoch"]),
            "best_reconstruction_loss": float(metrics["best_variance_normalized_reconstruction_loss"]),
            "single_shooting_reconstruction_loss": float(metrics["single_shooting_reconstruction_loss"]),
            "segmented_physics_gate_passed": bool(metrics["reconstruction_physics_gate"]["passed"]),
            "global_replay_physics_gate_passed": bool(metrics["single_shooting_physics_gate"]["passed"]),
            "h1_2019_mean_signed_residual": (float(np.mean(h1_2019["fitted_H1"] - h1_2019["observed_H1"])) if h1_2019 is not None else np.nan),
            "h1_2019_max_abs_residual": (float(np.max(np.abs(h1_2019["fitted_H1"] - h1_2019["observed_H1"]))) if h1_2019 is not None else np.nan),
        })
    beta = trajectory[["date"] + [f"beta_{strain}" for strain in STRAINS]].copy()
    beta["seed"] = spec.seed
    return rows, trajectory, beta, _contract_signature(config)


def _correlation_summary(beta_long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for strain in STRAINS:
        wide = beta_long.pivot(index="date", columns="seed", values=f"beta_{strain}").sort_index()
        for seed_a in wide.columns:
            for seed_b in wide.columns:
                if seed_b <= seed_a:
                    continue
                a, b = wide[seed_a].to_numpy(float), wide[seed_b].to_numpy(float)
                rows.append({
                    "strain": strain,
                    "seed_a": int(seed_a),
                    "seed_b": int(seed_b),
                    "pearson_r": float(np.corrcoef(a, b)[0, 1]),
                    "mean_centered_pearson_r": float(np.corrcoef(a - a.mean(), b - b.mean())[0, 1]),
                    "mean_absolute_difference": float(np.mean(np.abs(a - b))),
                })
    return pd.DataFrame(rows)


def _aggregate_summary(metric_rows: pd.DataFrame, correlation: pd.DataFrame) -> dict[str, Any]:
    per_strain: dict[str, Any] = {}
    for strain in STRAINS:
        subset = metric_rows[metric_rows["strain"] == strain]
        corr = correlation[correlation["strain"] == strain]
        per_strain[strain] = {
            "segmented_r2": {"min": float(subset.segmented_r2.min()), "median": float(subset.segmented_r2.median()), "max": float(subset.segmented_r2.max()), "mean": float(subset.segmented_r2.mean()), "sd": float(subset.segmented_r2.std(ddof=1))},
            "global_replay_r2": {"min": float(subset.global_replay_r2.min()), "median": float(subset.global_replay_r2.median()), "max": float(subset.global_replay_r2.max()), "mean": float(subset.global_replay_r2.mean()), "sd": float(subset.global_replay_r2.std(ddof=1))},
            "beta_pairwise_correlation": {"min": float(corr.pearson_r.min()), "median": float(corr.pearson_r.median()), "max": float(corr.pearson_r.max())},
        }
    return {"n_seeds": int(metric_rows.seed.nunique()), "per_strain": per_strain}


def _plot(output: Path, metrics: pd.DataFrame, beta: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12.5, 7.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.35))
    ax_fit = fig.add_subplot(grid[0, 0])
    ax_global = fig.add_subplot(grid[0, 1])
    ax_loss = fig.add_subplot(grid[0, 2])
    strains = list(STRAINS)
    xpos = np.arange(1, len(strains) + 1)
    for axis, col, label in [(ax_fit, "segmented_r2", "Segmented reconstruction $R^2$"), (ax_global, "global_replay_r2", "Global single-shooting replay $R^2$")]:
        values = [metrics.loc[metrics.strain == strain, col].to_numpy(float) for strain in strains]
        box = axis.boxplot(values, positions=xpos, widths=0.58, patch_artist=True, showmeans=True)
        for patch, strain in zip(box["boxes"], strains):
            patch.set_facecolor(COLORS[strain]); patch.set_alpha(0.35)
        for index, strain in enumerate(strains):
            data = values[index]
            jitter = np.linspace(-0.095, 0.095, len(data))
            axis.scatter(np.full(len(data), xpos[index]) + jitter, data, color=COLORS[strain], edgecolor="black", linewidth=0.35, s=28, zorder=3)
        axis.set_xticks(xpos, strains)
        axis.set_ylabel(label)
        axis.axhline(0.0, lw=0.7, color="0.45", ls="--")
        axis.grid(axis="y", alpha=0.25)
    loss_by_seed = metrics.drop_duplicates("seed").sort_values("seed")
    ax_loss.plot(loss_by_seed.seed, loss_by_seed.best_reconstruction_loss, marker="o", color="#333333", lw=1.2)
    ax_loss.set_xticks(loss_by_seed.seed.to_list())
    ax_loss.set_xlabel("Training seed")
    ax_loss.set_ylabel("Best variance-normalized reconstruction loss")
    ax_loss.grid(axis="y", alpha=0.25)
    for index, strain in enumerate(strains):
        axis = fig.add_subplot(grid[1, index])
        wide = beta.pivot(index="date", columns="seed", values=f"beta_{strain}").sort_index()
        dates = wide.index
        arr = wide.to_numpy(float)
        axis.fill_between(dates, np.min(arr, axis=1), np.max(arr, axis=1), color=COLORS[strain], alpha=0.18, label="range across 5 retrains")
        axis.plot(dates, np.median(arr, axis=1), color=COLORS[strain], lw=1.35, label="median")
        axis.plot(dates, wide[0], color="black", lw=0.75, alpha=0.75, label="seed 0 primary")
        axis.set_title(strain)
        axis.set_ylabel(r"Fitted $\beta$ (day$^{-1}$)")
        axis.grid(axis="y", alpha=0.22)
        if index == 0:
            axis.legend(frameon=False, loc="upper right", fontsize=7.6)
    fig.suptitle("Formal five-seed stability check: pre-2020 weekly-mean Hard-RK4 M1 reconstruction", fontsize=11, fontweight="bold")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"formal_m1_five_seed_stability.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("SIRS_PINN_v2/outputs/hong_kong_multiseed_stability/hk_pre2020_wm_ms26_calendar_m1_v1"))
    parser.add_argument("--seed0-dir", type=Path, default=Path("SIRS_PINN_v2/outputs/hong_kong_multiple_shooting_reconstruction/hk_pre2020_wm_ms26_seed0_calendar_m1_v2_retry"))
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs = _specs(root, args.seed0_dir.resolve())
    metric_rows: list[dict[str, Any]] = []
    beta_frames: list[pd.DataFrame] = []
    signatures: dict[int, dict[str, Any]] = {}
    for spec in specs:
        rows, _, beta, signature = _read_run(spec)
        metric_rows.extend(rows)
        beta_frames.append(beta)
        signatures[spec.seed] = signature
    reference = signatures[0]
    mismatch = {str(seed): signature for seed, signature in signatures.items() if signature != reference}
    if mismatch:
        raise RuntimeError(f"configuration mismatch relative to seed 0: {json.dumps(mismatch, indent=2)}")
    metrics = pd.DataFrame(metric_rows).sort_values(["strain", "seed"])
    beta = pd.concat(beta_frames, ignore_index=True)
    correlations = _correlation_summary(beta)
    metrics.to_csv(root / "five_seed_metrics.csv", index=False)
    correlations.to_csv(root / "five_seed_beta_pairwise_correlations.csv", index=False)
    beta.to_csv(root / "five_seed_beta_trajectories.csv", index=False)
    summary = {
        "schema": "hong_kong_formal_m1_five_seed_stability/v1",
        "purpose": "training-seed robustness check for the in-sample pre-2020 reconstruction; no causal or forecasting claim",
        "seed0_role": "immutable primary reference",
        "seeds": [spec.seed for spec in specs],
        "fixed_contract": reference,
        "all_physics_gates_passed": bool(metrics.segmented_physics_gate_passed.all() and metrics.global_replay_physics_gate_passed.all()),
        **_aggregate_summary(metrics, correlations),
        "files": {"metrics": "five_seed_metrics.csv", "beta_pairwise_correlations": "five_seed_beta_pairwise_correlations.csv", "beta_trajectories": "five_seed_beta_trajectories.csv", "figure": "formal_m1_five_seed_stability.(png|pdf|svg)"},
    }
    with (root / "five_seed_stability_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    _plot(root, metrics, beta)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
