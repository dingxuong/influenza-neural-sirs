"""Weather-only SHAP for a validated Hong Kong beta handoff.

The calendar-aware M1 network binds its calendar basis to the complete
trajectory length. Therefore SHAP is evaluated target-week by target-week:
weather samples are passed through the trained weather pathway while the
calendar logit for the target observation date is held fixed. This preserves
the M1 nuisance-baseline contract and avoids treating dates or incidence as
predictors.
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
import shap
import torch
import torch.nn as nn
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


def _load_model(run_dir: Path) -> tuple[torch.nn.Module, Mapping[str, Any]]:
    try:
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu")
    except (OSError, RuntimeError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load checkpoint for SHAP: {error}") from error
    model_class = checkpoint.get("model_class")
    kwargs = checkpoint.get("model_kwargs")
    state = checkpoint.get("model_state_dict")
    if not isinstance(kwargs, Mapping) or not isinstance(state, Mapping):
        raise BetaInterpretationContractError("checkpoint is not replayable for SHAP")
    if model_class == "IndependentStrainCalendarRawLogitBetaNet":
        model = IndependentStrainCalendarRawLogitBetaNet(**kwargs)
    elif model_class == "IndependentStrainRawLogitBetaNet":
        model = IndependentStrainRawLogitBetaNet(**kwargs)
    else:
        raise BetaInterpretationContractError(f"unsupported SHAP model class: {model_class}")
    try:
        model = model.to(dtype=torch.float64, device="cpu")
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise BetaInterpretationContractError(f"SHAP checkpoint replay failed: {error}") from error
    model.eval()
    return model, checkpoint


class _TargetWeekWeatherWrapper(nn.Module):
    """Physical beta output for one date with calendar held fixed."""

    def __init__(self, model: nn.Module, target_index: int):
        super().__init__()
        self.model = model
        self.target_index = int(target_index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SHAP may use float32 internally. The audited checkpoint remains
        # float64; the final cast preserves gradients from the SHAP input.
        weather = x.to(dtype=torch.float64)
        if isinstance(self.model, IndependentStrainCalendarRawLogitBetaNet):
            weather_raw, _ = IndependentStrainRawLogitBetaNet.forward(self.model, weather)
            calendar_logits = self.model.calendar_raw_logits()[self.target_index].reshape(1, 3)
            raw = weather_raw + calendar_logits
        else:
            raw, _ = self.model(weather)
        beta = F.softplus(raw) + torch.finfo(raw.dtype).eps
        return beta.to(dtype=x.dtype)


def compute_target_week_shap(
    model: nn.Module,
    weather: np.ndarray,
    *,
    background_size: int = 32,
    nsamples: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """Return SHAP values with shape ``(T, 3, 4, 7)``.

    The empirical background consists of weather sequences sampled from the
    locked trajectory. For every target week, the calendar logit is fixed to
    that target date while SHAP varies only weather inputs.
    """
    x_np = np.asarray(weather, dtype=np.float32)
    if x_np.ndim != 3 or x_np.shape[1:] != (4, 7):
        raise ValueError("expected weather shape (T,4,7)")
    if background_size < 4 or nsamples < 8:
        raise ValueError("background_size must be >=4 and nsamples >=8")
    n = x_np.shape[0]
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(n, size=min(background_size, n), replace=False)
    background = torch.as_tensor(x_np[bg_idx], dtype=torch.float32)
    values = np.empty((n, 3, 4, 7), dtype=np.float64)
    for target_index in range(n):
        wrapper = _TargetWeekWeatherWrapper(model, target_index).eval()
        explainer = shap.GradientExplainer(wrapper, background)
        sample = torch.as_tensor(x_np[target_index:target_index + 1], dtype=torch.float32)
        shap_values = explainer.shap_values(sample, nsamples=nsamples, rseed=seed + target_index)
        array = np.asarray(shap_values, dtype=np.float64)
        if array.ndim == 4 and array.shape[0] == 1:
            array = array[0]
        if array.shape == (4, 7, 3):
            array = np.moveaxis(array, -1, 0)
        elif array.shape == (3, 4, 7):
            pass
        else:
            raise BetaInterpretationContractError(f"unexpected SHAP output shape at target {target_index}: {array.shape}")
        values[target_index] = array
    return values


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    names = ["shap_summary.csv", "shap_values.npz", "manifest.json"]
    return {name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size} for name in names}


def build_shap_artifact(
    *, run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path,
    handoff_dir: str | Path, output_dir: str | Path, background_size: int = 32,
    nsamples: int = 64, seed: int = 0,
) -> Path:
    handoff = Path(handoff_dir).resolve(strict=True)
    verify_beta_interpretation_handoff(handoff)
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    model, checkpoint = _load_model(inputs.source_run)
    shap_values = compute_target_week_shap(
        model, inputs.weather, background_size=background_size,
        nsamples=nsamples, seed=seed,
    )

    root = Path(output_dir)
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite SHAP directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    try:
        np.savez_compressed(
            root / "shap_values.npz",
            dates=inputs.dates,
            shap_values=shap_values,
            feature_order=np.asarray(FEATURES),
            lag_week_order=np.asarray(inputs.lag_order, dtype=np.int64),
            strain_order=np.asarray(STRAINS),
        )
        rows: list[dict[str, Any]] = []
        for strain_index, strain in enumerate(STRAINS):
            abs_values = np.abs(shap_values[:, strain_index]).mean(axis=0)
            signed_values = shap_values[:, strain_index].mean(axis=0)
            total = float(abs_values.sum())
            for lag_index, lag in enumerate(inputs.lag_order):
                for feature_index, feature in enumerate(FEATURES):
                    value = float(abs_values[lag_index, feature_index])
                    rows.append({
                        "strain": strain,
                        "lag_week": int(lag),
                        "feature": feature,
                        "mean_abs_shap": value,
                        "mean_signed_shap": float(signed_values[lag_index, feature_index]),
                        "global_share": value / total if total > 0.0 else 0.0,
                    })
        _write_csv(
            root / "shap_summary.csv", rows,
            ["strain", "lag_week", "feature", "mean_abs_shap", "mean_signed_shap", "global_share"],
        )
        manifest = {
            "schema": "hong_kong_beta_weather_shap/v1",
            "created_at_utc": _utc(),
            "source_handoff": str(handoff),
            "source_run": str(inputs.source_run),
            "source_diagnostics": str(inputs.diagnostics_dir),
            "source_handoff_sha256": _sha256(handoff / "beta_interpretation_handoff.json"),
            "model_class": checkpoint.get("model_class"),
            "method": "shap.GradientExplainer_target_week_weather_only",
            "background": "empirical weather sequences sampled from the locked trajectory",
            "background_size": int(min(background_size, inputs.weather.shape[0])),
            "nsamples": int(nsamples),
            "seed": int(seed),
            "calendar_policy": "target-week calendar logit held fixed; calendar basis is nuisance metadata",
            "predictors": "weekly_mean weather only",
            "incidence_used_as_predictor": False,
            "future_or_holdout_incidence_allowed": False,
            "forecast_claim_authorized": False,
            "causal_claim_authorized": False,
            "interpretation": "association / attribution for fitted beta only",
            "shape": {"dates": int(len(inputs.dates)), "strains": 3, "lags": 4, "features": 7},
            "shap_version": getattr(shap, "__version__", "unknown"),
        }
        _atomic_json(root / "manifest.json", manifest)
        _atomic_json(root / "SUCCESS.json", {
            "schema": "hong_kong_beta_weather_shap_success/v1",
            "status": "success",
            "success_written_last": True,
            "completed_at_utc": _utc(),
            "artifact_inventory": _inventory(root),
        })
    except BaseException:
        raise
    return root
