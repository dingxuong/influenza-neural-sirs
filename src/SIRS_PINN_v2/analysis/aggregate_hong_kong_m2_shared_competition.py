"""Aggregate the predeclared M2 shared-competition grid against the immutable M1 reference.

The script is intentionally an audit, not a model-selection routine.  It reports
all configured kappa cells and separates segmented multiple-shooting fit from
the required global single-shooting replay diagnostic.  kappa is externally
fixed in each M2 run and is never interpreted as an identified immune parameter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 8.0, "axes.labelsize": 8.0,
    "axes.titlesize": 9.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0, "svg.fonttype": "none", "pdf.fonttype": 42,
})
import matplotlib.pyplot as plt
import numpy as np

STRAINS = ("H1", "H3", "B")
COLORS = {"M1 (independent)": "#4C566A", "M2 kappa=0.1": "#4C78A8", "M2 kappa=0.5": "#F58518", "M2 kappa=1": "#54A24B", "M2 kappa=1.0": "#54A24B"}
DEFAULT_M1 = Path("SIRS_PINN_v2/outputs/hong_kong_multiple_shooting_reconstruction/hk_pre2020_wm_ms26_seed0_calendar_m1_v2_retry")


class M2AggregationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    denom = float(np.square(y - y.mean()).sum())
    if denom <= np.finfo(float).eps:
        return float("nan")
    return float(1.0 - np.square(y - yhat).sum() / denom)


def _rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y - yhat))))


def _mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def _read_trajectory(run: Path) -> list[dict[str, str]]:
    with (run / "trajectory.csv").open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_completed(run: Path) -> None:
    required = ["_SUCCESS.json", "config.json", "reconstruction_metrics.json", "trajectory.csv", "beta_attention.npz", "single_shooting_diagnostic.npz"]
    missing = [name for name in required if not (run / name).is_file()]
    if missing:
        raise M2AggregationError(f"incomplete run {run}: missing {missing}")
    success = _read_json(run / "_SUCCESS.json")
    if success.get("status") != "success":
        raise M2AggregationError(f"run {run} is not marked successful")


def _contract_summary(config: dict[str, Any]) -> dict[str, Any]:
    rc = config.get("runner_config", {})
    return {
        "trajectory_id": config.get("trajectory", {}).get("trajectory_id"),
        "input_shape": config.get("input_shape"),
        "representation": config.get("representation_contract", {}).get("representation"),
        "lag_order": config.get("lag_order"),
        "model_variant": config.get("model_variant", rc.get("model_variant")),
        "epochs": rc.get("epochs"),
        "segment_weeks": rc.get("segment_weeks"),
        "seed": rc.get("seed"),
        "rho": config.get("rho_fixed", rc.get("rho")),
        "beta_contract": config.get("beta_parameterization", {}).get("beta_output_contract"),
        "calendar_contract": config.get("beta_parameterization", {}).get("calendar_baseline", {}).get("contract"),
        "dynamics_variant": config.get("dynamics_variant", rc.get("dynamics_variant", "independent_sirs")),
        "competition_kappa_per_day": config.get("competition_kappa_per_day", rc.get("competition_kappa", 0.0)),
    }


def _run_label(run: Path, *, is_m1: bool) -> tuple[str, float]:
    if is_m1:
        return "M1 (independent)", 0.0
    config = _read_json(run / "config.json")
    summary = _contract_summary(config)
    kappa = float(summary["competition_kappa_per_day"])
    return f"M2 kappa={kappa:g}", kappa


def _extract_run(run: Path, *, is_m1: bool, beta_reference: np.ndarray | None) -> tuple[list[dict[str, Any]], np.ndarray]:
    _validate_completed(run)
    config = _read_json(run / "config.json")
    metrics = _read_json(run / "reconstruction_metrics.json")
    contract = _contract_summary(config)
    label, kappa = _run_label(run, is_m1=is_m1)
    if not is_m1:
        if contract["dynamics_variant"] != "shared_heterologous_competition" or not (kappa > 0.0):
            raise M2AggregationError(f"{run} is not a valid fixed-positive shared-competition M2 cell")
    archive = np.load(run / "beta_attention.npz", allow_pickle=False)
    beta = np.asarray(archive["beta"], dtype=float)
    if beta.shape != (309, 3) or not np.isfinite(beta).all() or np.any(beta <= 0.0):
        raise M2AggregationError(f"invalid beta trajectory in {run}")
    diagnostic = np.load(run / "single_shooting_diagnostic.npz", allow_pickle=False)
    observed_global = np.asarray(diagnostic["observed_incidence"], dtype=float)
    fitted_global = np.asarray(diagnostic["fitted_incidence"], dtype=float)
    if observed_global.shape != (309, 3) or fitted_global.shape != (309, 3):
        raise M2AggregationError(f"invalid global replay arrays in {run}")
    trajectory = _read_trajectory(run)
    if len(trajectory) != 309:
        raise M2AggregationError(f"expected 309 rows in {run / 'trajectory.csv'}, got {len(trajectory)}")
    rows: list[dict[str, Any]] = []
    for si, strain in enumerate(STRAINS):
        observed = np.asarray([float(row[f"observed_{strain}"]) for row in trajectory], dtype=float)
        fitted = np.asarray([float(row[f"fitted_{strain}"]) for row in trajectory], dtype=float)
        mask2019 = np.asarray([row["date"] >= "2019-01-01" for row in trajectory], dtype=bool)
        beta_corr = 1.0 if beta_reference is None else float(np.corrcoef(beta_reference[:, si], beta[:, si])[0, 1])
        rows.append({
            "model": label, "is_m1": is_m1, "kappa_per_day": kappa, "strain": strain,
            "segmented_r2": float(metrics["per_strain"][strain]["r2"]),
            "segmented_rmse": float(metrics["per_strain"][strain]["rmse"]),
            "segmented_mae": float(metrics["per_strain"][strain]["mae"]),
            "global_replay_r2": _r2(observed_global[:, si], fitted_global[:, si]),
            "global_replay_rmse": _rmse(observed_global[:, si], fitted_global[:, si]),
            "h1_2019_rmse": _rmse(observed[mask2019], fitted[mask2019]) if strain == "H1" else float("nan"),
            "h1_2019_mae": _mae(observed[mask2019], fitted[mask2019]) if strain == "H1" else float("nan"),
            "h1_2019_mean_signed_residual": float(np.mean(fitted[mask2019] - observed[mask2019])) if strain == "H1" else float("nan"),
            "h1_2019_observed_peak": float(np.max(observed[mask2019])) if strain == "H1" else float("nan"),
            "h1_2019_fitted_peak": float(np.max(fitted[mask2019])) if strain == "H1" else float("nan"),
            "beta_correlation_vs_m1": beta_corr,
            "segmented_physics_gate_passed": bool(metrics["reconstruction_physics_gate"]["passed"]),
            "global_physics_gate_passed": bool(metrics["single_shooting_physics_gate"]["passed"]),
            "best_epoch": int(metrics["best_epoch"]),
            "best_variance_normalized_reconstruction_loss": float(metrics["best_variance_normalized_reconstruction_loss"]),
            "run_directory": str(run).replace("\\", "/"),
            **contract,
        })
    return rows, beta


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _plot(rows: list[dict[str, Any]], out: Path) -> None:
    models = ["M1 (independent)", "M2 kappa=0.1", "M2 kappa=0.5", "M2 kappa=1"]
    present = [model for model in models if any(row["model"] == model for row in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), constrained_layout=True)
    x = np.arange(len(STRAINS)); width = 0.78 / len(present)
    metrics = [("segmented_r2", "Segmented reconstruction R²", "a"), ("global_replay_r2", "Global single-shooting replay R²", "b")]
    for ax, (key, label, panel) in zip(axes[0], metrics):
        for mi, model in enumerate(present):
            vals = [next(row[key] for row in rows if row["model"] == model and row["strain"] == strain) for strain in STRAINS]
            ax.bar(x - 0.39 + width * (mi + 0.5), vals, width=width, color=COLORS[model], label=model, edgecolor="white", linewidth=0.35)
        ax.axhline(0.0, color="#5C6773", lw=0.65, zorder=0)
        ax.set_xticks(x, STRAINS); ax.set_ylabel(label); ax.set_title(f"{panel}  {label}", loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1, 0]
    vals = [next(row["h1_2019_rmse"] for row in rows if row["model"] == model and row["strain"] == "H1") for model in present]
    ax.bar(np.arange(len(present)), vals, color=[COLORS[m] for m in present], edgecolor="white", linewidth=0.35)
    ax.set_xticks(np.arange(len(present)), [m.replace("M1 (independent)", "M1").replace("M2 kappa=", "M2\nκ=") for m in present])
    ax.set_ylabel("H1 2019 segmented RMSE"); ax.set_title("c  H1 peak-year residual diagnostic", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1, 1]
    for strain, marker in zip(STRAINS, ("o", "s", "^")):
        vals = [next(row["beta_correlation_vs_m1"] for row in rows if row["model"] == model and row["strain"] == strain) for model in present]
        ax.plot(np.arange(len(present)), vals, marker=marker, color={"H1":"#7B2CBF","H3":"#C73E1D","B":"#167D9A"}[strain], label=strain, lw=1.25, ms=4.0)
    ax.set_ylim(-0.05, 1.05); ax.set_xticks(np.arange(len(present)), [m.replace("M1 (independent)", "M1").replace("M2 kappa=", "M2\nκ=") for m in present])
    ax.set_ylabel("β(t) correlation with M1"); ax.set_title("d  Fitted-rate trajectory displacement", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(title="Strain", frameon=False, loc="lower left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present), frameon=False, bbox_to_anchor=(0.51, 1.035))
    fig.savefig(out / "formal_m2_shared_competition_comparison.png", dpi=450, bbox_inches="tight")
    fig.savefig(out / "formal_m2_shared_competition_comparison.pdf", bbox_inches="tight")
    fig.savefig(out / "formal_m2_shared_competition_comparison.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m2-root", type=Path, default=Path("SIRS_PINN_v2/outputs/hong_kong_m2_shared_competition_grid/hk_pre2020_wm_ms26_calendar_m1_m2shared_kappa_grid_v1"))
    parser.add_argument("--m1-reference", type=Path, default=DEFAULT_M1)
    parser.add_argument("--allow-partial", action="store_true", help="for diagnostics only; final manuscript artifact must use complete grid")
    args = parser.parse_args()
    root = args.m2_root.resolve(); m1 = args.m1_reference.resolve()
    if not (root / "protocol.json").is_file(): raise M2AggregationError(f"missing protocol.json in {root}")
    protocol = _read_json(root / "protocol.json")
    cells = [("kappa_0p1", 0.1), ("kappa_0p5", 0.5), ("kappa_1p0", 1.0)]
    completed = [(name, kappa) for name, kappa in cells if (root / name / "_SUCCESS.json").is_file()]
    if not args.allow_partial and len(completed) != len(cells):
        missing = [name for name, _ in cells if name not in {n for n, _ in completed}]
        raise M2AggregationError(f"grid incomplete; refusing final aggregation. Missing: {missing}")
    if not completed: raise M2AggregationError("no successful M2 cells found")
    m1_rows, beta_reference = _extract_run(m1, is_m1=True, beta_reference=None)
    rows = list(m1_rows)
    for name, expected_kappa in completed:
        cell_rows, _ = _extract_run(root / name, is_m1=False, beta_reference=beta_reference)
        if not np.isclose(cell_rows[0]["kappa_per_day"], expected_kappa, rtol=0.0, atol=1e-12):
            raise M2AggregationError(f"kappa mismatch for {name}")
        rows.extend(cell_rows)
    _write_csv(root / "m2_comparator_metrics_by_model_strain.csv", rows)
    _plot(rows, root)
    summary = {
        "schema": "hong_kong_m2_shared_competition_aggregation/v1",
        "status": "partial" if len(completed) != len(cells) else "complete",
        "purpose": "Predeclared structural-comparator audit; all cells are reported and kappa is not an identified biological parameter.",
        "protocol_sha256": _sha256(root / "protocol.json"),
        "m1_reference": str(m1).replace("\\", "/"),
        "included_cells": [{"directory": name, "kappa_per_day": kappa} for name, kappa in completed],
        "missing_cells": [name for name, _ in cells if name not in {n for n, _ in completed}],
        "row_count": len(rows),
        "physics_gates_all_passed": bool(all(row["segmented_physics_gate_passed"] and row["global_physics_gate_passed"] for row in rows)),
        "metric_definitions": {
            "segmented_r2": "R² of multiple-shooting reconstruction, not a forecast metric",
            "global_replay_r2": "R² from one initial state over the full horizon using fitted beta(t); a closure diagnostic",
            "h1_2019_rmse": "RMSE over dated segmented H1 residuals from 2019-01-01 onward",
            "beta_correlation_vs_m1": "Pearson correlation between physical daily beta trajectories; descriptive displacement measure",
        },
    }
    (root / "m2_comparator_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# M2 shared-heterologous-competition comparator report", "",
        "This is a predeclared, fixed-κ structural comparator. It is not an immune-network estimate, causal analysis, forecast evaluation, or model-selection exercise.", "",
        f"Aggregation status: **{summary['status']}**. Included cells: " + ", ".join(f"κ={c['kappa_per_day']:g}" for c in summary["included_cells"]) + ".",
        "", "## Required interpretation", "",
        "- Compare segmented reconstruction and global replay separately; a local segment fit cannot establish global dynamical closure.",
        "- Report every predeclared κ cell. Do not identify a ‘best’ κ or call it a fitted cross-immunity rate.",
        "- Treat changes in H1 2019 RMSE and β(t) correlation as descriptive structural sensitivity, not proof of a particular epidemiological mechanism.",
        "", "## Artifacts", "",
        "- `m2_comparator_metrics_by_model_strain.csv`: all displayed numerical results.",
        "- `formal_m2_shared_competition_comparison.{png,pdf,svg}`: four-panel comparison figure.",
        "- `m2_comparator_summary.json`: protocol-linked machine-readable audit.",
    ]
    (root / "M2_SHARED_COMPETITION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

