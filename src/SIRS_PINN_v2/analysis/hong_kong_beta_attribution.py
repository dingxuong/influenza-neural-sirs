"""Auditable weather attribution for a validated Hong Kong beta handoff.

The module computes integrated gradients of the *checkpoint-replayed physical
beta* with respect to weekly-mean weather and lag inputs. The calendar term is
kept fixed as a date-only nuisance baseline. Incidence is never loaded or used
as a predictor. Results are association/attribution for the fitted beta, not a
causal effect estimate.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError,
    load_beta_interpretation_inputs,
    verify_beta_interpretation_handoff,
)
from SIRS_PINN_v2.models.networks import (
    IndependentStrainCalendarRawLogitBetaNet,
    IndependentStrainRawLogitBetaNet,
)

STRAINS = ("H1", "H3", "B")
FEATURES = ("Temp_mean", "AH_mean", "SO2_mean", "NO2_mean", "RSP_mean", "O3_mean", "UV_Index_mean")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    temporary.replace(path)


def _load_model(run_dir: Path) -> torch.nn.Module:
    try:
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu")
    except (OSError, RuntimeError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load checkpoint for attribution: {error}") from error
    model_class = checkpoint.get("model_class")
    kwargs = checkpoint.get("model_kwargs")
    state = checkpoint.get("model_state_dict")
    if not isinstance(kwargs, Mapping) or not isinstance(state, Mapping):
        raise BetaInterpretationContractError("checkpoint is not replayable for attribution")
    if model_class == "IndependentStrainCalendarRawLogitBetaNet":
        model = IndependentStrainCalendarRawLogitBetaNet(**kwargs)
    elif model_class == "IndependentStrainRawLogitBetaNet":
        model = IndependentStrainRawLogitBetaNet(**kwargs)
    else:
        raise BetaInterpretationContractError(f"unsupported attribution model class: {model_class}")
    try:
        model = model.to(dtype=torch.float64, device="cpu")
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise BetaInterpretationContractError(f"attribution checkpoint replay failed: {error}") from error
    model.eval()
    return model


def integrated_gradients_weather(
    model: torch.nn.Module,
    weather: np.ndarray,
    *,
    steps: int = 32,
) -> np.ndarray:
    """Return IG with shape ``(T, strain, lag, feature)`` for physical beta."""
    if steps < 8:
        raise ValueError("integrated-gradient steps must be at least 8")
    x_np = np.asarray(weather, dtype=np.float64)
    if x_np.ndim != 3 or x_np.shape[-2:] != (4, 7):
        raise ValueError("expected weather shape (T,4,7)")
    baseline_np = np.broadcast_to(x_np.mean(axis=0, keepdims=True), x_np.shape).copy()
    delta_np = x_np - baseline_np
    delta = torch.as_tensor(delta_np, dtype=torch.float64)
    baseline = torch.as_tensor(baseline_np, dtype=torch.float64)
    total_grad = torch.zeros((x_np.shape[0], 3, 4, 7), dtype=torch.float64)
    alphas = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)[1:]
    for alpha in alphas:
        sample = (baseline + alpha * delta).requires_grad_(True)
        raw, _ = model(sample)
        beta = F.softplus(raw) + torch.finfo(raw.dtype).eps
        for strain_index in range(3):
            grad = torch.autograd.grad(
                beta[:, strain_index].sum(), sample, retain_graph=strain_index < 2,
                create_graph=False, allow_unused=False,
            )[0]
            total_grad[:, strain_index] += grad
    return (delta.unsqueeze(1) * (total_grad / float(steps))).detach().numpy()


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    names = ["attribution_summary.csv", "attention_summary.csv", "weather_integrated_gradients.npz", "manifest.json"]
    return {name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size} for name in names}


def build_attribution(
    *, run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path,
    handoff_dir: str | Path, output_dir: str | Path, steps: int = 32,
) -> Path:
    handoff = Path(handoff_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    model = _load_model(inputs.source_run)
    ig = integrated_gradients_weather(model, inputs.weather, steps=steps)

    root = Path(output_dir)
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite attribution directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    try:
        np.savez_compressed(
            root / "weather_integrated_gradients.npz",
            dates=inputs.dates,
            integrated_gradients=ig,
            baseline_weather=np.broadcast_to(inputs.weather.mean(axis=0, keepdims=True), inputs.weather.shape),
            feature_order=np.asarray(FEATURES),
            lag_week_order=np.asarray(inputs.lag_order, dtype=np.int64),
            strain_order=np.asarray(STRAINS),
        )
        attribution_rows: list[dict[str, Any]] = []
        for s, strain in enumerate(STRAINS):
            abs_values = np.abs(ig[:, s]).mean(axis=0)
            signed_values = ig[:, s].mean(axis=0)
            total = float(abs_values.sum())
            for lag_index, lag in enumerate(inputs.lag_order):
                for feature_index, feature in enumerate(FEATURES):
                    value = float(abs_values[lag_index, feature_index])
                    attribution_rows.append({
                        "strain": strain,
                        "lag_week": int(lag),
                        "feature": feature,
                        "mean_abs_integrated_gradient": value,
                        "mean_signed_integrated_gradient": float(signed_values[lag_index, feature_index]),
                        "global_share": value / total if total > 0.0 else 0.0,
                    })
        _write_csv(
            root / "attribution_summary.csv", attribution_rows,
            ["strain", "lag_week", "feature", "mean_abs_integrated_gradient", "mean_signed_integrated_gradient", "global_share"],
        )
        attention_rows: list[dict[str, Any]] = []
        for s, strain in enumerate(STRAINS):
            weights = inputs.attention[:, s]
            entropy = -np.sum(weights * np.log(np.clip(weights, 1e-15, None)), axis=1)
            dominant = np.argmax(weights, axis=1)
            for lag_index, lag in enumerate(inputs.lag_order):
                attention_rows.append({
                    "strain": strain,
                    "lag_week": int(lag),
                    "mean_attention": float(weights[:, lag_index].mean()),
                    "dominant_lag_fraction": float(np.mean(dominant == lag_index)),
                    "mean_entropy": float(entropy.mean()),
                })
        _write_csv(root / "attention_summary.csv", attention_rows, ["strain", "lag_week", "mean_attention", "dominant_lag_fraction", "mean_entropy"])
        manifest = {
            "schema": "hong_kong_beta_weather_attribution/v1",
            "created_at_utc": _utc(),
            "source_handoff": str(handoff),
            "source_run": str(inputs.source_run),
            "source_diagnostics": str(inputs.diagnostics_dir),
            "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
            "model_class": inputs.metadata["model_class"],
            "method": "integrated_gradients_of_checkpoint_replayed_physical_beta",
            "baseline": "per-lag-feature temporal mean across the locked trajectory",
            "steps": int(steps),
            "predictors": "weekly_mean weather only; calendar baseline held fixed as date nuisance",
            "incidence_used_as_predictor": False,
            "forecast_claim_authorized": False,
            "causal_claim_authorized": False,
            "interpretation": "association / attribution for fitted beta only",
            "shape": {"dates": int(len(inputs.dates)), "strains": 3, "lags": 4, "features": 7},
        }
        _atomic_json(root / "manifest.json", manifest)
        _atomic_json(root / "SUCCESS.json", {
            "schema": "hong_kong_beta_weather_attribution_success/v1",
            "status": "success",
            "success_written_last": True,
            "completed_at_utc": _utc(),
            "artifact_inventory": _inventory(root),
        })
    except BaseException:
        raise
    return root
