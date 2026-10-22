"""Fail-closed audit for the Hong Kong mechanism-rich PySR v3 artifact."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError

ROUTES = {"weather_eta", "calendar_eta"}
STRAINS = {"H1", "H3", "B"}
REQUIRED_FILES = {"manifest.json", "SUCCESS.json", "equations.csv", "candidate_metrics.csv", "selection_summary.csv", "block_metrics.csv"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_bool_series(values: Any, *, name: str):
    """Parse persisted boolean flags without treating the string ``"False"`` as truthy."""
    import pandas as pd

    def parse(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "true":
                return True
            if normalized == "false":
                return False
        return None

    parsed = values.map(parse)
    if parsed.isna().any():
        bad = sorted({str(value) for value in values[parsed.isna()].tolist()})
        raise BetaInterpretationContractError(f"invalid boolean values in {name}: {bad}")
    return parsed.astype(bool)


def _load(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except Exception as error:
        raise BetaInterpretationContractError(f"invalid JSON: {path}: {error}") from error
    if not isinstance(value, dict):
        raise BetaInterpretationContractError(f"JSON object required: {path}")
    return value


def verify_pysr_v3_artifact(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    missing = sorted(name for name in REQUIRED_FILES if not (root / name).is_file())
    if missing:
        raise BetaInterpretationContractError(f"PySR v3 artifact missing files: {missing}")
    manifest = _load(root / "manifest.json")
    success = _load(root / "SUCCESS.json")
    if manifest.get("schema") != "hong_kong_beta_pysr/v3_mechanism_rich":
        raise BetaInterpretationContractError("unexpected PySR v3 manifest schema")
    if success.get("schema") != "hong_kong_beta_pysr_success/v3_mechanism_rich" or success.get("status") != "success":
        raise BetaInterpretationContractError("PySR v3 SUCCESS contract failed")
    if not success.get("success_written_last"):
        raise BetaInterpretationContractError("SUCCESS.json is not marked as written last")
    for key in ("incidence_used_as_predictor", "future_or_holdout_incidence_allowed",
                "forecast_claim_authorized", "causal_claim_authorized"):
        if manifest.get(key) is not False:
            raise BetaInterpretationContractError(f"forbidden v3 claim/input flag not false: {key}")
    operators = manifest.get("operators", {})
    if "exp" not in operators.get("unary", []) or "sin" not in operators.get("unary", []):
        raise BetaInterpretationContractError("v3 nonlinear operator contract missing exp or sin")
    inventory = success.get("artifact_inventory")
    if not isinstance(inventory, dict) or not inventory:
        raise BetaInterpretationContractError("missing v3 artifact inventory")
    for relative, record in inventory.items():
        path = root / relative
        if not path.is_file():
            raise BetaInterpretationContractError(f"inventory file missing: {relative}")
        if record.get("sha256") != _sha256(path) or int(record.get("size_bytes", -1)) != path.stat().st_size:
            raise BetaInterpretationContractError(f"inventory hash/size mismatch: {relative}")
    import pandas as pd
    candidates = pd.read_csv(root / "candidate_metrics.csv")
    selections = pd.read_csv(root / "selection_summary.csv")
    blocks = pd.read_csv(root / "block_metrics.csv")
    if set(zip(candidates.route, candidates.strain)) != {(route, strain) for route in ROUTES for strain in STRAINS}:
        raise BetaInterpretationContractError("candidate metrics do not cover all route×strain pairs")
    if not _strict_bool_series(candidates["finite_prediction"], name="candidate_metrics.finite_prediction").all():
        raise BetaInterpretationContractError("non-finite candidate prediction present")
    expected_selections = {(route, strain, kind) for route in ROUTES for strain in STRAINS for kind in ("pysr_best", "best_r2", "mechanism_rich")}
    observed = {(row.route, row.strain, row.selection) for row in selections.itertuples()}
    if observed != expected_selections:
        raise BetaInterpretationContractError("selection summary does not cover all required selection types")
    available = _strict_bool_series(selections["available"], name="selection_summary.available")
    expected_blocks = {
        (str(row.route), str(row.strain), str(row.selection))
        for row, is_available in zip(selections.itertuples(index=False), available)
        if is_available
    }
    observed_blocks = set(zip(blocks.route, blocks.strain, blocks.selection))
    if observed_blocks != expected_blocks:
        raise BetaInterpretationContractError("block metrics coverage is inconsistent with available selections")
    if (blocks.groupby(["route", "strain", "selection"]).size() != 3).any():
        raise BetaInterpretationContractError("each available selection must have exactly three contiguous blocks")
    return {
        "status": "verified", "output_dir": str(root),
        "routes": sorted(ROUTES), "strains": sorted(STRAINS),
        "candidate_rows": int(len(candidates)), "selection_rows": int(len(selections)),
        "mechanism_rich_available": int(selections[(selections.selection == "mechanism_rich") & available].shape[0]),
    }
