"""Fail-closed replay contract for Hong Kong beta-network interpretation.

This module bridges a completed, audited Hard-RK4 reconstruction to later
feature-attribution and symbolic-regression analyses.  It validates source
artifact inventories, both physics gates, the independent trajectory/data
identity, the raw-logit-v2 beta contract, and a fresh checkpoint replay before
it permits a fitted beta response to be interpreted.

It deliberately exposes only weather/calendar representation metadata and the
replayed beta network.  Incidence is never returned as a SHAP/PySR predictor.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from SIRS_PINN_v2.analysis.hong_kong_reconstruction_diagnostics import (
    ReconstructionDiagnosticsError,
    build_reconstruction_diagnostics,
    verify_reconstruction_diagnostics,
)
from SIRS_PINN_v2.data.abc_representations import MEAN_FEATURES, load_abc_representations
from SIRS_PINN_v2.models.networks import (
    IndependentStrainCalendarRawLogitBetaNet,
    IndependentStrainRawLogitBetaNet,
)
from SIRS_PINN_v2.training.multiple_shooting_reconstruction import BETA_OUTPUT_CONTRACT_RAW_LOGIT

SCHEMA_V1 = "hong_kong_beta_interpretation_handoff/v1"
SCHEMA_V2 = "hong_kong_beta_interpretation_handoff/v2"
SCHEMA = SCHEMA_V2
SUCCESS_FILENAME = "SUCCESS.json"
STRAINS = ("H1", "H3", "B")
REPLAY_ABS_TOL = 1.0e-11


class BetaInterpretationContractError(ValueError):
    """Raised when a reconstruction cannot be safely used for beta interpretation."""


@dataclass(frozen=True)
class BetaInterpretationInputs:
    """Validated predictor-only input and fitted beta response for downstream analyses."""

    dates: np.ndarray
    weather: np.ndarray
    beta: np.ndarray
    attention: np.ndarray
    feature_order: tuple[str, ...]
    lag_order: tuple[int, ...]
    strains: tuple[str, ...]
    source_run: Path
    diagnostics_dir: Path
    metadata: Mapping[str, Any]
    calendar_basis: np.ndarray | None = None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(root: Path, names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    return {
        name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size}
        for name in names
    }


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temp = Path(handle.name)
    temp.replace(path)


def _load_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BetaInterpretationContractError(f"cannot load {name}: {error}") from error
    if not isinstance(value, dict):
        raise BetaInterpretationContractError(f"{name} must be a JSON object")
    return value


def _readonly(values: Any, *, dtype: Any) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype)).copy()
    array.setflags(write=False)
    return array


def _require(value: bool, message: str) -> None:
    if not value:
        raise BetaInterpretationContractError(message)


def _select_trajectory(bundle: Any, requested: str) -> Any:
    wanted = {"pre_2020": "hk_trajectory_2014_2019", "post_2022": "hk_trajectory_2023_2025"}.get(requested)
    if wanted is None:
        raise BetaInterpretationContractError("source trajectory requested field is invalid")
    candidates = [item for item in bundle.trajectories if item.trajectory_id == wanted]
    _require(len(candidates) == 1, "dataset does not expose exactly the source independent trajectory")
    return candidates[0]


def _load_beta_attention(run_dir: Path, expected_dates: np.ndarray, expected_lags: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    path = run_dir / "beta_attention.npz"
    try:
        with np.load(path, allow_pickle=False) as archive:
            dates = np.asarray(archive["dates"], dtype=str)
            beta = np.asarray(archive["beta"], dtype=np.float64)
            attention = np.asarray(archive["attention"], dtype=np.float64)
            lags = tuple(int(x) for x in np.asarray(archive["lag_week_order"], dtype=np.int64).tolist())
    except (OSError, KeyError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load beta_attention.npz: {error}") from error
    _require(np.array_equal(dates, expected_dates.astype(str)), "beta artifact dates do not match source trajectory")
    _require(lags == expected_lags, "beta artifact lag order does not match representation contract")
    shape = (expected_dates.size, len(STRAINS))
    _require(beta.shape == shape and np.isfinite(beta).all() and np.all(beta > 0.0), "beta artifact must be finite, positive and (T,3)")
    _require(attention.shape == (expected_dates.size, len(STRAINS), len(expected_lags)), "attention artifact shape mismatch")
    _require(np.isfinite(attention).all() and np.all(attention >= 0.0), "attention artifact is non-finite/negative")
    _require(np.allclose(attention.sum(axis=-1), 1.0, rtol=0.0, atol=1.0e-12), "attention artifact is not a temporal simplex")
    return beta, attention


def _annual_calendar_basis(dates: np.ndarray) -> np.ndarray:
    normalized = np.asarray(dates, dtype="datetime64[D]")
    day_numbers = normalized.astype("int64").astype(np.float64)
    phase = 2.0 * np.pi * day_numbers / 365.2425
    return np.column_stack((np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase))).astype(np.float64)


def _tensor_to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _validate_checkpoint(checkpoint: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    _require(checkpoint.get("schema") == "hong_kong_multiple_shooting_checkpoint/v2", "checkpoint schema is not supported")
    _require(checkpoint.get("estimand") == "in_sample_ode_constrained_reconstruction", "checkpoint is not the locked reconstruction estimand")
    _require(checkpoint.get("forecast_claim_authorized") is False, "checkpoint permits a forecast claim")
    model_class = checkpoint.get("model_class")
    supported = {"IndependentStrainRawLogitBetaNet", "IndependentStrainCalendarRawLogitBetaNet"}
    _require(model_class in supported, "checkpoint does not use a supported audited raw-logit beta model")
    parameterization = checkpoint.get("beta_parameterization")
    _require(isinstance(parameterization, Mapping), "checkpoint beta parameterization missing")
    _require(parameterization.get("beta_model_class") == model_class, "checkpoint beta model metadata mismatch")
    _require(parameterization.get("beta_output_semantics") == BETA_OUTPUT_CONTRACT_RAW_LOGIT, "checkpoint beta output is not raw-logit v2")
    _require(parameterization.get("beta_positivity_transform") == "softplus_plus_epsilon_once", "checkpoint beta transform is not exactly-once softplus")
    _require(checkpoint.get("rho_fixed") == 1.62, "checkpoint rho is not the locked primary value")
    _require(checkpoint.get("no_policy_gap_bridge") is True, "checkpoint does not prohibit policy-gap bridging")
    _require(checkpoint.get("dataset_identity_sha256") == config.get("dataset_identity_sha256"), "checkpoint/dataset identity mismatch")
    contract = config.get("representation_contract")
    _require(isinstance(contract, Mapping), "source representation contract is missing")
    _require(checkpoint.get("representation_contract_sha256") == contract.get("contract_sha256"), "checkpoint/representation contract mismatch")
    trajectory = config.get("trajectory")
    _require(isinstance(trajectory, Mapping) and checkpoint.get("trajectory_id") == trajectory.get("trajectory_id"), "checkpoint/trajectory mismatch")
    model_kwargs = checkpoint.get("model_kwargs")
    state = checkpoint.get("model_state_dict")
    _require(isinstance(model_kwargs, Mapping) and isinstance(state, Mapping), "checkpoint has no replayable model")
    if model_class == "IndependentStrainCalendarRawLogitBetaNet":
        basis = _tensor_to_numpy(model_kwargs.get("calendar_basis")) if "calendar_basis" in model_kwargs else None
        _require(basis is not None and basis.ndim == 2 and basis.shape[1] == 4 and np.isfinite(basis).all(), "calendar checkpoint basis is missing/invalid")
        amplitudes = _tensor_to_numpy(model_kwargs.get("calendar_harmonic_amplitudes")) if "calendar_harmonic_amplitudes" in model_kwargs else None
        _require(amplitudes is not None and amplitudes.shape == (2,) and np.isfinite(amplitudes).all() and np.all(amplitudes > 0.0), "calendar checkpoint amplitudes are missing/invalid")
    return dict(model_kwargs)


def _replay_model(*, checkpoint: Mapping[str, Any], weather: np.ndarray, expected_beta: np.ndarray, expected_attention: np.ndarray) -> dict[str, float]:
    kwargs = _validate_checkpoint(checkpoint, {"dataset_identity_sha256": checkpoint["dataset_identity_sha256"], "representation_contract": {"contract_sha256": checkpoint["representation_contract_sha256"]}, "trajectory": {"trajectory_id": checkpoint["trajectory_id"]}})
    _require(kwargs.get("input_dim") == weather.shape[-1] and kwargs.get("seq_len") == weather.shape[-2], "checkpoint model dimensions do not match weather representation")
    model_class = checkpoint.get("model_class")
    try:
        if model_class == "IndependentStrainCalendarRawLogitBetaNet":
            model = IndependentStrainCalendarRawLogitBetaNet(**kwargs).to(dtype=torch.float64, device="cpu")
        else:
            model = IndependentStrainRawLogitBetaNet(**kwargs).to(dtype=torch.float64, device="cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise BetaInterpretationContractError(f"checkpoint model replay failed: {error}") from error
    model.eval()
    with torch.no_grad():
        raw, attention = model(torch.as_tensor(np.array(weather, dtype=np.float64, copy=True), dtype=torch.float64, device="cpu"))
        beta = F.softplus(raw) + torch.finfo(raw.dtype).eps
    beta_array = beta.cpu().numpy()
    attention_array = attention.cpu().numpy()
    beta_error = float(np.max(np.abs(beta_array - expected_beta)))
    attention_error = float(np.max(np.abs(attention_array - expected_attention)))
    _require(beta_error <= REPLAY_ABS_TOL, f"checkpoint replay beta mismatch ({beta_error:.3e})")
    _require(attention_error <= REPLAY_ABS_TOL, f"checkpoint replay attention mismatch ({attention_error:.3e})")
    return {"max_abs_beta_error": beta_error, "max_abs_attention_error": attention_error}


def load_beta_interpretation_inputs(run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path) -> BetaInterpretationInputs:
    """Validate and load predictor-only beta interpretation inputs.

    The returned object intentionally contains only weather predictors, fitted
    beta, attention and immutable metadata. Incidence values are not returned.
    """
    run = Path(run_dir).resolve(strict=True)
    diagnostics = Path(diagnostics_dir).resolve(strict=True)
    data_root = Path(dataset_dir).resolve(strict=True)
    try:
        source_audit = build_reconstruction_diagnostics(run)
        verified_diagnostic = verify_reconstruction_diagnostics(diagnostics)
    except ReconstructionDiagnosticsError as error:
        raise BetaInterpretationContractError(f"reconstruction audit contract failed: {error}") from error
    document = _load_json(diagnostics / "reconstruction_diagnostics.json", "reconstruction_diagnostics.json")
    source = document.get("source_run")
    _require(isinstance(source, Mapping), "diagnostic has no source run record")
    _require(Path(str(source.get("path"))).resolve(strict=True) == run, "diagnostic belongs to a different source run")
    _require(source.get("artifact_inventory") == source_audit["source_run"]["artifact_inventory"], "diagnostic source inventory differs from current run")
    _require(document.get("claim_boundary", {}).get("forecast_claim_authorized") is False, "diagnostic permits forecast claim")
    _require(document.get("claim_boundary", {}).get("causal_claim_authorized") is False, "diagnostic permits causal claim")
    _require(document.get("physics_gate", {}).get("segmented", {}).get("passed") is True, "segmented physics gate did not pass")
    _require(document.get("physics_gate", {}).get("full_single_shooting", {}).get("passed") is True, "full single-shooting physics gate did not pass")
    _require(verified_diagnostic["source_run"] == str(run), "diagnostic verifier source path mismatch")

    config = _load_json(run / "config.json", "config.json")
    handoff = _load_json(run / "interpretation_handoff.json", "interpretation_handoff.json")
    _require(handoff.get("forecast_claim_authorized") is False and handoff.get("causal_claim_authorized") is False, "interpretation handoff claim boundary failed")
    _require(handoff.get("shap_analysis", {}).get("target_use") == "no incidence labels are inputs to SHAP attribution", "handoff permits incidence as SHAP input")
    _require("future incidence" in handoff.get("pysr_analysis", {}).get("forbidden_inputs", []), "handoff does not forbid future incidence for PySR")
    _require(config.get("rho_fixed") == 1.62 and config.get("no_policy_gap_bridge") is True, "source config violates primary protocol")
    beta_parameterization = config.get("beta_parameterization")
    _require(isinstance(beta_parameterization, Mapping) and beta_parameterization.get("beta_output_contract") == BETA_OUTPUT_CONTRACT_RAW_LOGIT, "source config beta contract mismatch")
    trajectory = config.get("trajectory")
    representation = config.get("representation_contract")
    _require(isinstance(trajectory, Mapping) and isinstance(representation, Mapping), "source trajectory/representation contract missing")
    _require(representation.get("representation") == "weekly_mean", "current beta interpretation only accepts weekly_mean")
    _require(tuple(representation.get("feature_order", ())) == MEAN_FEATURES, "weather feature order differs from weekly_mean contract")
    lag_order = tuple(int(value) for value in representation.get("lag_order", ()))
    _require(lag_order == (4, 3, 2, 1), "weather lag order is not the locked [4,3,2,1] contract")

    bundle = load_abc_representations(data_root)
    item = _select_trajectory(bundle, str(trajectory.get("requested")))
    _require(item.trajectory_id == trajectory.get("trajectory_id"), "loaded data trajectory does not match source config")
    _require(bundle.dataset_identity_sha256 == config.get("dataset_identity_sha256"), "current data identity differs from source reconstruction")
    current_contract = bundle.contracts["weekly_mean"]
    _require(current_contract.get("contract_sha256") == representation.get("contract_sha256"), "current representation contract differs from source reconstruction")
    dates = np.asarray(item.dates, dtype="datetime64[D]").astype(str)
    _require(dates.size == int(trajectory.get("n_weeks")), "current trajectory length differs from source reconstruction")
    _require(dates[0] == trajectory.get("outcome_start") and dates[-1] == trajectory.get("outcome_end"), "current trajectory dates differ from source reconstruction")
    weather = np.asarray(item.representation("weekly_mean"), dtype=np.float64)
    _require(weather.shape == (dates.size, 4, len(MEAN_FEATURES)) and np.isfinite(weather).all(), "weather representation is invalid")
    _require(sha256(np.ascontiguousarray(weather).tobytes()).hexdigest() == config.get("environment_sha256"), "weather bytes differ from source reconstruction")
    beta, attention = _load_beta_attention(run, dates, lag_order)

    try:
        checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu")
    except (OSError, RuntimeError, ValueError) as error:
        raise BetaInterpretationContractError(f"cannot load checkpoint: {error}") from error
    _require(isinstance(checkpoint, Mapping), "checkpoint is not a mapping")
    model_kwargs = _validate_checkpoint(checkpoint, config)
    calendar_basis = None
    if checkpoint.get("model_class") == "IndependentStrainCalendarRawLogitBetaNet":
        calendar_basis = _readonly(_tensor_to_numpy(model_kwargs["calendar_basis"]), dtype=np.float64)
        _require(calendar_basis.shape == (dates.size, 4), "calendar basis shape does not match source trajectory")
        _require(np.array_equal(calendar_basis, _annual_calendar_basis(dates)), "calendar basis does not match source dates")
    replay = _replay_model(checkpoint=checkpoint, weather=weather, expected_beta=beta, expected_attention=attention)
    handoff_schema = SCHEMA_V2 if checkpoint.get("model_class") == "IndependentStrainCalendarRawLogitBetaNet" else SCHEMA_V1
    metadata = {
        "schema": handoff_schema,
        "model_class": checkpoint.get("model_class"),
        "source_run": str(run),
        "diagnostics_dir": str(diagnostics),
        "dataset_dir": str(data_root),
        "source_success_sha256": _sha256(run / "_SUCCESS.json"),
        "diagnostics_success_sha256": _sha256(diagnostics / SUCCESS_FILENAME),
        "trajectory": {key: trajectory[key] for key in ("requested", "trajectory_id", "n_weeks", "outcome_start", "outcome_end")},
        "dataset_identity_sha256": bundle.dataset_identity_sha256,
        "representation_contract_sha256": current_contract["contract_sha256"],
        "feature_order": list(MEAN_FEATURES),
        "lag_order": list(lag_order),
        "beta_response": "checkpoint-replayed positive physical beta per day",
        "predictor_policy": {
            "allowed_predictors": "weekly_mean weather lag representation only; calendar basis is fixed date nuisance metadata",
            "calendar_basis_is_shap_predictor": False,
            "incidence_is_shap_predictor": False,
            "future_or_holdout_incidence_allowed": False,
            "synthetic_beta_truth_allowed": False,
        },
        "claim_boundary": {
            "estimand": "in_sample_ode_constrained_reconstruction",
            "forecast_claim_authorized": False,
            "causal_claim_authorized": False,
            "interpretation": "feature attribution / association for fitted beta only",
        },
        "checkpoint_replay": replay,
        "calendar_baseline": config.get("beta_parameterization", {}).get("calendar_baseline"),
    }
    return BetaInterpretationInputs(
        dates=_readonly(dates, dtype=str), weather=_readonly(weather, dtype=np.float64),
        beta=_readonly(beta, dtype=np.float64), attention=_readonly(attention, dtype=np.float64),
        feature_order=MEAN_FEATURES, lag_order=lag_order, strains=STRAINS,
        source_run=run, diagnostics_dir=diagnostics, metadata=metadata, calendar_basis=calendar_basis,
    )


def build_beta_interpretation_handoff(run_dir: str | Path, diagnostics_dir: str | Path, dataset_dir: str | Path) -> dict[str, Any]:
    """Build immutable metadata documenting a validated beta interpretation source."""
    inputs = load_beta_interpretation_inputs(run_dir, diagnostics_dir, dataset_dir)
    document = dict(inputs.metadata)
    document["created_at_utc"] = _utc()
    document["input_shape"] = list(inputs.weather.shape)
    document["response_shape"] = list(inputs.beta.shape)
    document["attention_shape"] = list(inputs.attention.shape)
    document["array_hashes"] = {
        "dates_sha256": sha256(np.ascontiguousarray(inputs.dates.astype("U10")).tobytes()).hexdigest(),
        "weather_sha256": sha256(np.ascontiguousarray(inputs.weather).tobytes()).hexdigest(),
        "fitted_beta_sha256": sha256(np.ascontiguousarray(inputs.beta).tobytes()).hexdigest(),
        "attention_sha256": sha256(np.ascontiguousarray(inputs.attention).tobytes()).hexdigest(),
    }
    return document


def write_beta_interpretation_handoff(document: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write a new immutable handoff directory; overwrite is fail-closed."""
    if document.get("schema") not in {SCHEMA_V1, SCHEMA_V2}:
        raise BetaInterpretationContractError("cannot write an unrecognized interpretation handoff schema")
    root = Path(output_dir)
    if root.exists():
        raise BetaInterpretationContractError(f"refusing to overwrite interpretation handoff directory: {root}")
    root.mkdir(parents=True, exist_ok=False)
    try:
        _atomic_json(root / "beta_interpretation_handoff.json", document)
        inventory = _inventory(root, ("beta_interpretation_handoff.json",))
        _atomic_json(root / SUCCESS_FILENAME, {
            "schema": "hong_kong_beta_interpretation_handoff_success/v1",
            "status": "success",
            "success_written_last": True,
            "completed_at_utc": _utc(),
            "artifact_inventory": inventory,
        })
    except BaseException:
        raise
    return root


def verify_beta_interpretation_handoff(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir).resolve(strict=True)
    success = _load_json(root / SUCCESS_FILENAME, SUCCESS_FILENAME)
    _require(success.get("schema") == "hong_kong_beta_interpretation_handoff_success/v1", "interpretation success schema mismatch")
    _require(success.get("status") == "success" and success.get("success_written_last") is True, "interpretation success marker failed")
    inventory = success.get("artifact_inventory")
    _require(isinstance(inventory, Mapping) and set(inventory) == {"beta_interpretation_handoff.json"}, "interpretation output inventory mismatch")
    entry = inventory["beta_interpretation_handoff.json"]
    target = root / "beta_interpretation_handoff.json"
    _require(isinstance(entry, Mapping) and target.is_file(), "interpretation handoff artifact missing")
    _require(entry.get("size_bytes") == target.stat().st_size and entry.get("sha256") == _sha256(target), "interpretation handoff digest mismatch")
    document = _load_json(target, "beta_interpretation_handoff.json")
    schema = document.get("schema")
    _require(schema in {SCHEMA_V1, SCHEMA_V2}, "interpretation handoff schema mismatch")
    model_class = document.get("model_class")
    expected_model = (
        "IndependentStrainCalendarRawLogitBetaNet" if schema == SCHEMA_V2
        else "IndependentStrainRawLogitBetaNet"
    )
    _require(model_class == expected_model, "interpretation handoff schema/model-class mismatch")
    policy = document.get("predictor_policy", {})
    _require(isinstance(policy, Mapping), "interpretation predictor policy is missing")
    _require(policy.get("incidence_is_shap_predictor") is False, "interpretation handoff permits incidence as SHAP input")
    _require(policy.get("future_or_holdout_incidence_allowed") is False, "interpretation handoff permits future/holdout incidence")
    _require(policy.get("calendar_basis_is_shap_predictor", False) is False, "interpretation handoff permits calendar basis as SHAP input")
    if schema == SCHEMA_V2:
        baseline = document.get("calendar_baseline")
        _require(isinstance(baseline, Mapping), "calendar handoff is missing its baseline contract")
        _require(baseline.get("calendar_is_separate_from_weather_attention") is True, "calendar baseline is not separated from weather attention")
        _require(baseline.get("weekly_free_time_forcing_allowed") is False, "calendar handoff permits weekly free time forcing")
    _require(document.get("claim_boundary", {}).get("forecast_claim_authorized") is False, "interpretation handoff permits forecast claim")
    _require(document.get("claim_boundary", {}).get("causal_claim_authorized") is False, "interpretation handoff permits causal claim")
    return {"status": "verified", "output_dir": str(root), "source_run": document.get("source_run")}


__all__ = [
    "SCHEMA", "SUCCESS_FILENAME", "BetaInterpretationContractError", "BetaInterpretationInputs",
    "build_beta_interpretation_handoff", "load_beta_interpretation_inputs",
    "verify_beta_interpretation_handoff", "write_beta_interpretation_handoff",
]


