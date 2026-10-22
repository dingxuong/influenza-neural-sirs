"""Aggregate the auditable gamma × omega retraining sensitivity for formal HK M1.

The analysis intentionally treats gamma and omega as fixed scenario parameters, rather
than selected/identified parameters.  It reports segmented fit, global replay,
physics gates, and beta shape changes relative to the immutable primary model.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAINS = ("H1", "H3", "B")
PRIMARY_ID = "g1over3_o1over180"
PRIMARY_SOURCE = Path("SIRS_PINN_v2/outputs/hong_kong_multiple_shooting_reconstruction/hk_pre2020_wm_ms26_seed0_calendar_m1_v2_retry")
CELLS = (
    ("g0p25_o1over365", 0.25, 1.0 / 365.0),
    ("g0p25_o1over180", 0.25, 1.0 / 180.0),
    ("g0p25_o1over90", 0.25, 1.0 / 90.0),
    ("g1over3_o1over365", 1.0 / 3.0, 1.0 / 365.0),
    (PRIMARY_ID, 1.0 / 3.0, 1.0 / 180.0),
    ("g1over3_o1over90", 1.0 / 3.0, 1.0 / 90.0),
    ("g0p5_o1over365", 0.5, 1.0 / 365.0),
    ("g0p5_o1over180", 0.5, 1.0 / 180.0),
    ("g0p5_o1over90", 0.5, 1.0 / 90.0),
)


def r2(y: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y - fitted) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / ss_tot


def load(run_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], pd.DataFrame]:
    metrics = json.loads((run_dir / "reconstruction_metrics.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "single_shooting_diagnostic.npz") as data:
        single = {key: np.array(data[key]) for key in data.files}
    trajectory = pd.read_csv(run_dir / "trajectory.csv")
    return metrics, single, trajectory


def _cell_dir(output_root: Path, cell_id: str, primary_dir: Path) -> Path:
    return primary_dir if cell_id == PRIMARY_ID else output_root / cell_id


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--primary-dir", type=Path, default=PRIMARY_SOURCE)
    args = p.parse_args()
    output_root = args.output_root
    primary_dir = args.primary_dir
    protocol = json.loads((output_root / "protocol.json").read_text(encoding="utf-8"))

    primary_metrics, primary_single, primary_trajectory = load(primary_dir)
    primary_beta = primary_trajectory[[f"beta_{s}" for s in STRAINS]].to_numpy(float)

    rows: list[dict[str, Any]] = []
    beta_rows: list[dict[str, Any]] = []
    all_pass = True
    for cell_id, gamma, omega in CELLS:
        run_dir = _cell_dir(output_root, cell_id, primary_dir)
        if not (run_dir / "_SUCCESS.json").exists():
            raise SystemExit(f"Missing successful run for {cell_id}: {run_dir}")
        metrics, single, trajectory = load(run_dir)
        beta = trajectory[[f"beta_{s}" for s in STRAINS]].to_numpy(float)
        global_r2 = r2(single["observed_incidence"], single["fitted_incidence"])
        dates = pd.to_datetime(trajectory["date"])
        in_2019 = (dates >= "2019-01-01") & (dates <= "2019-12-31")
        row: dict[str, Any] = {
            "cell_id": cell_id,
            "is_primary_reference": cell_id == PRIMARY_ID,
            "gamma_per_day": gamma,
            "gamma_mean_infectious_days": 1.0 / gamma,
            "omega_per_day": omega,
            "omega_mean_immune_days": 1.0 / omega,
            "best_epoch": metrics["best_epoch"],
            "segmented_variance_normalized_loss": metrics["best_variance_normalized_reconstruction_loss"],
            "continuity_loss_unweighted": metrics["continuity_loss_unweighted"],
            "segmented_gate_passed": metrics["reconstruction_physics_gate"]["passed"],
            "global_gate_passed": metrics["single_shooting_physics_gate"]["passed"],
            "global_variance_normalized_loss": metrics["single_shooting_reconstruction_loss"],
        }
        all_pass = all_pass and bool(row["segmented_gate_passed"]) and bool(row["global_gate_passed"])
        for index, strain in enumerate(STRAINS):
            row[f"segmented_r2_{strain}"] = metrics["per_strain"][strain]["r2"]
            row[f"segmented_rmse_{strain}"] = metrics["per_strain"][strain]["rmse"]
            row[f"global_replay_r2_{strain}"] = float(global_r2[index])
            observed = trajectory.loc[in_2019, f"observed_{strain}"].to_numpy(float)
            fitted = trajectory.loc[in_2019, f"fitted_{strain}"].to_numpy(float)
            row[f"rmse_2019_{strain}"] = float(np.sqrt(np.mean((observed - fitted) ** 2)))
            corr = float(np.corrcoef(primary_beta[:, index], beta[:, index])[0, 1])
            row[f"beta_corr_vs_primary_{strain}"] = corr
            beta_rows.append({"cell_id": cell_id, "strain": strain, "week_index": np.arange(beta.shape[0]), "beta": beta[:, index]})
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(output_root / "gamma_omega_sensitivity_metrics.csv", index=False)
    pd.DataFrame(beta_rows).to_csv(output_root / "gamma_omega_sensitivity_beta_trajectories.csv", index=False)

    # A readable publication-support table, not a multiple-comparison significance test.
    display = frame[["cell_id", "gamma_mean_infectious_days", "omega_mean_immune_days", "segmented_r2_H1", "segmented_r2_H3", "segmented_r2_B", "global_replay_r2_H1", "global_replay_r2_H3", "global_replay_r2_B", "beta_corr_vs_primary_H1", "beta_corr_vs_primary_H3", "beta_corr_vs_primary_B"]].copy()
    display.to_csv(output_root / "gamma_omega_sensitivity_display_table.csv", index=False)

    # Evidence-first figure: each panel shows an estimand distinct from the others.
    gammas = sorted(frame.gamma_per_day.unique())
    omegas = sorted(frame.omega_per_day.unique())
    fig, axes = plt.subplots(3, 3, figsize=(13.4, 10.6), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    for col, strain in enumerate(STRAINS):
        for row_index, (metric, label, vmin, vmax) in enumerate((
            (f"segmented_r2_{strain}", f"Segmented reconstruction $R^2$ ({strain})", 0.0, 1.0),
            (f"global_replay_r2_{strain}", f"Global replay $R^2$ ({strain})", -0.2, 1.0),
            (f"beta_corr_vs_primary_{strain}", f"$\\beta(t)$ corr. versus primary ({strain})", 0.0, 1.0),
        )):
            ax = axes[row_index, col]
            matrix = np.full((len(gammas), len(omegas)), np.nan)
            for i, gamma in enumerate(gammas):
                for j, omega in enumerate(omegas):
                    matrix[i, j] = frame.loc[(frame.gamma_per_day == gamma) & (frame.omega_per_day == omega), metric].iloc[0]
            im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(len(gammas)):
                for j in range(len(omegas)):
                    value = matrix[i, j]
                    ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8, color="white" if value < (vmin + vmax) / 2 else "black")
            ax.set_title(label, fontsize=10, fontweight="bold")
            ax.set_xticks(range(len(omegas)), ["365 d", "180 d", "90 d"])
            ax.set_yticks(range(len(gammas)), ["4 d", "3 d", "2 d"])
            if row_index == 2:
                ax.set_xlabel("Mean immune duration $(1/\\omega)$")
            if col == 0:
                ax.set_ylabel("Mean infectious duration $(1/\\gamma)$")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_root / f"formal_m1_gamma_omega_sensitivity.{ext}", dpi=350 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "schema": "hong_kong_formal_m1_gamma_omega_retraining_sensitivity/v1",
        "purpose": protocol["purpose"],
        "primary_reference": protocol["primary_reference"],
        "grid": protocol["grid"],
        "all_physics_gates_passed": bool(all_pass),
        "n_cells": int(len(frame)),
        "range_by_strain": {
            strain: {
                "segmented_r2": {"min": float(frame[f"segmented_r2_{strain}"].min()), "max": float(frame[f"segmented_r2_{strain}"].max())},
                "global_replay_r2": {"min": float(frame[f"global_replay_r2_{strain}"].min()), "max": float(frame[f"global_replay_r2_{strain}"].max())},
                "beta_correlation_vs_primary": {"min": float(frame[f"beta_corr_vs_primary_{strain}"].min()), "max": float(frame[f"beta_corr_vs_primary_{strain}"].max())},
            }
            for strain in STRAINS
        },
        "interpretation": "Conditional sensitivity across nine fixed gamma-omega scenarios with rho held at 1.62 and one seed. Results are not parameter estimates, confidence intervals, Bayesian posterior summaries, or a rule for choosing rates by training loss.",
        "files": {
            "metrics": "gamma_omega_sensitivity_metrics.csv",
            "display_table": "gamma_omega_sensitivity_display_table.csv",
            "beta_trajectories": "gamma_omega_sensitivity_beta_trajectories.csv",
            "figure": "formal_m1_gamma_omega_sensitivity.(png|pdf|svg)",
        },
    }
    (output_root / "gamma_omega_sensitivity_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
