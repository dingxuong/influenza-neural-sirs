"""Aggregate the additional multi-seed R2/R4/R6 history-window audit.

The analysis is intentionally a matched sensitivity audit. It summarizes seed 0
(the existing reference runs) plus seeds 1--4 for each history length. It does
not select a history window, estimate a biological delay distribution, or turn
min--max ranges into confidence intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAINS = ("H1", "H3", "B")
HISTORIES = (2, 4, 6)
SEEDS = (0, 1, 2, 3, 4)
DEFAULT_PARENT_ROOT = Path("SIRS_PINN_v2/outputs/hong_kong_history_sensitivity")
DEFAULT_MULTI_ROOT = DEFAULT_PARENT_ROOT / "hk_pre2020_wm_ms26_calendar_m1_r2r4r6_multiseed_v1"
SEED0_RUN_NAMES = {
    2: "hk_pre2020_wm_ms26_seed0_calendar_m1_r2_commonr6_v1",
    4: "hk_pre2020_wm_ms26_seed0_calendar_m1_r4_commonr6_v1",
    6: "hk_pre2020_wm_ms26_seed0_calendar_m1_r6_commonr6_v1",
}


def _r2(y: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y - fitted) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / ss_tot


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    required = (
        "_SUCCESS.json",
        "config.json",
        "reconstruction_metrics.json",
        "trajectory.csv",
        "single_shooting_diagnostic.npz",
    )
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        raise SystemExit(f"Incomplete run {run_dir}; missing {missing}")
    success = json.loads((run_dir / "_SUCCESS.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "reconstruction_metrics.json").read_text(encoding="utf-8"))
    trajectory = pd.read_csv(run_dir / "trajectory.csv")
    with np.load(run_dir / "single_shooting_diagnostic.npz") as data:
        single = {key: np.asarray(data[key]) for key in data.files}
    return success, config, trajectory, {"metrics": metrics, **single}


def _peak_summary(dates: pd.Series, observed: np.ndarray, fitted: np.ndarray) -> dict[str, Any]:
    obs_idx = int(np.nanargmax(observed))
    fit_idx = int(np.nanargmax(fitted))
    obs_date = pd.Timestamp(dates.iloc[obs_idx])
    fit_date = pd.Timestamp(dates.iloc[fit_idx])
    return {
        "observed_peak_date": obs_date.strftime("%Y-%m-%d"),
        "fitted_peak_date": fit_date.strftime("%Y-%m-%d"),
        "peak_timing_error_days": int((fit_date - obs_date).days),
        "observed_peak": float(observed[obs_idx]),
        "fitted_peak": float(fitted[fit_idx]),
    }


def _run_dir(parent_root: Path, multi_root: Path, history: int, seed: int) -> Path:
    if seed == 0:
        return parent_root / SEED0_RUN_NAMES[history]
    return multi_root / f"r{history}_seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--multi-root", type=Path, default=DEFAULT_MULTI_ROOT)
    args = parser.parse_args()
    parent_root = args.parent_root
    multi_root = args.multi_root

    loaded: dict[tuple[int, int], tuple[dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]] = {}
    for history in HISTORIES:
        for seed in SEEDS:
            run_dir = _run_dir(parent_root, multi_root, history, seed)
            success, config, trajectory, bundle = _load(run_dir)
            actual_seed = int(config["runner_config"]["seed"])
            if actual_seed != seed:
                raise SystemExit(f"Seed mismatch for {run_dir}: expected {seed}, found {actual_seed}")
            actual_history = int(config["history_sensitivity_contract"]["history_weeks"])
            if actual_history != history:
                raise SystemExit(f"History mismatch for {run_dir}: expected R{history}, found R{actual_history}")
            loaded[(history, seed)] = (success, config, trajectory, bundle)

    reference_dates: list[str] | None = None
    supports: set[tuple[str, str, int]] = set()
    for key, (_, _, trajectory, _) in loaded.items():
        dates = trajectory["date"].astype(str).tolist()
        if reference_dates is None:
            reference_dates = dates
        if dates != reference_dates:
            raise SystemExit(f"Date support mismatch for {key}")
        supports.add((dates[0], dates[-1], len(dates)))
    if len(supports) != 1:
        raise SystemExit(f"Runs do not share one support: {supports}")

    rows: list[dict[str, Any]] = []
    beta_rows: list[dict[str, Any]] = []
    peak_rows: list[dict[str, Any]] = []
    for history in HISTORIES:
        for seed in SEEDS:
            _, config, trajectory, bundle = loaded[(history, seed)]
            metrics = bundle["metrics"]
            dates = pd.to_datetime(trajectory["date"])
            beta = trajectory[[f"beta_{s}" for s in STRAINS]].to_numpy(float)
            global_r2 = _r2(bundle["observed_incidence"], bundle["fitted_incidence"])
            _, _, r4_trajectory, _ = loaded[(4, seed)]
            r4_beta = r4_trajectory[[f"beta_{s}" for s in STRAINS]].to_numpy(float)
            if r4_trajectory["date"].astype(str).tolist() != trajectory["date"].astype(str).tolist():
                raise SystemExit(f"R{history}/seed {seed} does not share support with same-seed R4")
            contract = config["history_sensitivity_contract"]
            row: dict[str, Any] = {
                "history_weeks": history,
                "label": f"R{history}",
                "seed": seed,
                "common_support_weeks": int(contract["common_support_weeks"]),
                "input_shape": "x".join(map(str, config["input_shape"])),
                "lag_order": ",".join(map(str, config["lag_order"])),
                "date_start": dates.iloc[0].strftime("%Y-%m-%d"),
                "date_end": dates.iloc[-1].strftime("%Y-%m-%d"),
                "n_weeks": int(len(dates)),
                "best_epoch": int(metrics["best_epoch"]),
                "selected_variance_normalized_loss": float(metrics["best_variance_normalized_reconstruction_loss"]),
                "continuity_loss_unweighted": float(metrics["continuity_loss_unweighted"]),
                "global_variance_normalized_loss": float(metrics["single_shooting_reconstruction_loss"]),
                "segmented_gate_passed": bool(metrics["reconstruction_physics_gate"]["passed"]),
                "global_gate_passed": bool(metrics["single_shooting_physics_gate"]["passed"]),
                "run_dir": str(_run_dir(parent_root, multi_root, history, seed).as_posix()),
            }
            in_2019 = (dates >= pd.Timestamp("2019-01-01")) & (dates <= pd.Timestamp("2019-12-31"))
            for idx, strain in enumerate(STRAINS):
                strain_metrics = metrics["per_strain"][strain]
                row[f"segmented_r2_{strain}"] = float(strain_metrics["r2"])
                row[f"segmented_rmse_{strain}"] = float(strain_metrics["rmse"])
                row[f"segmented_mae_{strain}"] = float(strain_metrics["mae"])
                row[f"global_replay_r2_{strain}"] = float(global_r2[idx])
                row[f"beta_corr_vs_same_seed_R4_{strain}"] = _corr(r4_beta[:, idx], beta[:, idx])
                observed_2019 = trajectory.loc[in_2019, f"observed_{strain}"].to_numpy(float)
                fitted_2019 = trajectory.loc[in_2019, f"fitted_{strain}"].to_numpy(float)
                row[f"rmse_2019_{strain}"] = float(np.sqrt(np.mean((observed_2019 - fitted_2019) ** 2)))
                peak = _peak_summary(dates[in_2019].reset_index(drop=True), observed_2019, fitted_2019)
                for key, value in peak.items():
                    row[f"2019_{key}_{strain}"] = value
                peak_rows.append({"history_weeks": history, "seed": seed, "strain": strain, **peak})
                for week_index, (date, value) in enumerate(zip(trajectory["date"], beta[:, idx])):
                    beta_rows.append({"history_weeks": history, "seed": seed, "strain": strain, "week_index": week_index, "date": date, "beta": float(value)})
            rows.append(row)

    frame = pd.DataFrame(rows).sort_values(["history_weeks", "seed"]).reset_index(drop=True)
    metrics_path = multi_root / "history_multiseed_metrics.csv"
    frame.to_csv(metrics_path, index=False)
    pd.DataFrame(beta_rows).to_csv(multi_root / "history_multiseed_beta_trajectories.csv", index=False)
    pd.DataFrame(peak_rows).to_csv(multi_root / "history_multiseed_2019_peaks.csv", index=False)

    metric_names = [
        *(f"segmented_r2_{s}" for s in STRAINS),
        *(f"global_replay_r2_{s}" for s in STRAINS),
        *(f"beta_corr_vs_same_seed_R4_{s}" for s in STRAINS),
        *(f"rmse_2019_{s}" for s in STRAINS),
    ]
    summary_rows: list[dict[str, Any]] = []
    for history in HISTORIES:
        subset = frame.loc[frame["history_weeks"] == history]
        for metric in metric_names:
            values = subset[metric].to_numpy(float)
            summary_rows.append({
                "history_weeks": history,
                "label": f"R{history}",
                "metric": metric,
                "n_seeds": int(len(values)),
                "min": float(np.min(values)),
                "q25": float(np.quantile(values, 0.25)),
                "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)),
                "max": float(np.max(values)),
                "all_gates_passed": bool(subset["segmented_gate_passed"].all() and subset["global_gate_passed"].all()),
            })
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(multi_root / "history_multiseed_summary_by_history.csv", index=False)

    # Manuscript-facing display table: seed medians and min--max ranges.
    display_rows: list[dict[str, Any]] = []
    for history in HISTORIES:
        subset = frame.loc[frame["history_weeks"] == history]
        row: dict[str, Any] = {"history_weeks": history, "label": f"R{history}", "n_seeds": len(subset)}
        for strain in STRAINS:
            for prefix in ("segmented_r2", "global_replay_r2", "beta_corr_vs_same_seed_R4"):
                values = subset[f"{prefix}_{strain}"].to_numpy(float)
                row[f"{prefix}_{strain}_median"] = float(np.median(values))
                row[f"{prefix}_{strain}_min"] = float(np.min(values))
                row[f"{prefix}_{strain}_max"] = float(np.max(values))
        row["all_segmented_gates_passed"] = bool(subset["segmented_gate_passed"].all())
        row["all_global_gates_passed"] = bool(subset["global_gate_passed"].all())
        display_rows.append(row)
    display_frame = pd.DataFrame(display_rows)
    display_frame.to_csv(multi_root / "history_multiseed_display_table.csv", index=False)

    # Median with min--max error bars, designed as a replacement for the seed-0 board.
    colors = {2: "#2b8cbe", 4: "#7b3294", 6: "#e34a33"}
    fig, axes = plt.subplots(3, 3, figsize=(12.8, 9.6), constrained_layout=True)
    metric_rows = (
        ("segmented_r2", "Segmented reconstruction $R^2$", (-0.15, 1.02)),
        ("global_replay_r2", "Global single-shooting replay $R^2$", (-0.18, 1.02)),
        ("beta_corr_vs_same_seed_R4", "$\\beta(t)$ correlation versus same-seed R4", (-1.02, 1.02)),
    )
    x = np.arange(len(HISTORIES))
    for row_idx, (prefix, ylabel, ylim) in enumerate(metric_rows):
        for col_idx, strain in enumerate(STRAINS):
            ax = axes[row_idx, col_idx]
            medians, lows, highs = [], [], []
            for history in HISTORIES:
                values = frame.loc[frame["history_weeks"] == history, f"{prefix}_{strain}"].to_numpy(float)
                medians.append(float(np.median(values)))
                lows.append(float(np.median(values) - np.min(values)))
                highs.append(float(np.max(values) - np.median(values)))
            ax.errorbar(x, medians, yerr=np.vstack([lows, highs]), fmt="o", color="black", ecolor="0.25", capsize=4, linewidth=1.2, markersize=5)
            for xi, history, value in zip(x, HISTORIES, medians):
                ax.scatter([xi], [value], color=colors[history], s=42, zorder=3, edgecolor="black", linewidth=0.5)
                ax.text(xi, value + (0.04 if value >= 0 else -0.05), f"{value:.3f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
            ax.axhline(0.0, color="0.35", linewidth=0.7)
            if prefix.startswith("beta_corr"):
                ax.axhline(1.0, color="0.55", linewidth=0.7, linestyle="--")
            ax.set_ylim(*ylim)
            ax.set_xticks(x, [f"R{h}" for h in HISTORIES])
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(strain, fontweight="bold" if row_idx == 0 else "normal", fontsize=11)
            if col_idx == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle("Matched history-length sensitivity across five optimisation seeds\n(median; bars show min--max; identical 307-week support)", fontsize=14, fontweight="bold")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(multi_root / f"formal_m1_history_multiseed_sensitivity.{ext}", dpi=350 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    all_gates = bool(frame["segmented_gate_passed"].all() and frame["global_gate_passed"].all())
    summary = {
        "schema": "hong_kong_formal_m1_history_multiseed_retraining_sensitivity/v1",
        "status": "complete",
        "purpose": "Quantify optimisation-initialisation sensitivity of R2/R4/R6 on identical outcome support.",
        "non_claim": "This comparison does not estimate a biological delay distribution, select an optimal lag, or establish a universal representation ranking. Min--max ranges are not confidence intervals.",
        "design": {
            "histories": list(HISTORIES),
            "seeds": list(SEEDS),
            "common_support": "2014-02-15 through 2019-12-28",
            "n_weeks": 307,
            "all_non_history_settings_matched": True,
            "same_seed_beta_reference": "R4 within each seed",
        },
        "all_physics_gates_passed": all_gates,
        "run_count": int(len(frame)),
        "files": {
            "metrics": "history_multiseed_metrics.csv",
            "summary_by_history": "history_multiseed_summary_by_history.csv",
            "display_table": "history_multiseed_display_table.csv",
            "beta_trajectories": "history_multiseed_beta_trajectories.csv",
            "peaks_2019": "history_multiseed_2019_peaks.csv",
            "figure": "formal_m1_history_multiseed_sensitivity.(png|pdf|svg)",
            "report": "HISTORY_MULTISEED_REPORT.md",
        },
    }
    (multi_root / "history_multiseed_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# Matched R2/R4/R6 history sensitivity across five optimisation seeds",
        "",
        "## Scope and interpretation contract",
        "",
        "This audit compares 2, 4 and 6 strictly antecedent weekly weather tokens on the identical 307-week outcome support from 2014-02-15 through 2019-12-28. It includes the existing seed-0 runs and four additional seeds per history. It quantifies optimisation and latent-path sensitivity; it does **not** estimate a biological delay distribution, select an optimal history, or establish a causal weather lag.",
        "",
        "## Seed-level results",
        "",
        frame[["history_weeks", "seed", "selected_variance_normalized_loss", "segmented_r2_H1", "segmented_r2_H3", "segmented_r2_B", "global_replay_r2_H1", "global_replay_r2_H3", "global_replay_r2_B", "beta_corr_vs_same_seed_R4_H1", "beta_corr_vs_same_seed_R4_H3", "beta_corr_vs_same_seed_R4_B", "segmented_gate_passed", "global_gate_passed"]].to_markdown(index=False, floatfmt=".6g"),
        "",
        "## Median and min--max summary",
        "",
        display_frame.to_markdown(index=False, floatfmt=".6g"),
        "",
        f"All {len(frame)} runs passed the segmented and global physics gates: **{all_gates}**.",
        "",
        "## Bounded conclusion",
        "",
        "The five-seed comparison should be used to determine whether the seed-0 R2 pattern is reproducible. Regardless of the ordering, the history window remains a conditional representation choice: the comparison cannot identify a biological delay. Global replay and beta-path ranges must be reported alongside local segment scores, because a history that improves local optimisation may still fail to close the full trajectory.",
        "",
        "## Files",
        "",
        "- `history_multiseed_metrics.csv`: complete seed-level metrics.",
        "- `history_multiseed_summary_by_history.csv`: metric-wise median, quartiles and min--max ranges.",
        "- `history_multiseed_display_table.csv`: compact manuscript-facing summary.",
        "- `history_multiseed_beta_trajectories.csv`: date-aligned beta trajectories.",
        "- `formal_m1_history_multiseed_sensitivity.(png|pdf|svg)`: median/range figure.",
    ]
    (multi_root / "HISTORY_MULTISEED_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
