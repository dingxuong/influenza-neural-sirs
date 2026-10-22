"""Fail-closed verifier for the versioned PySR v2 surrogate artifact."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError

STRAINS = ("H1", "H3", "B")
ROUTES = ("weather_eta", "calendar_eta")


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pysr_v2_artifact(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        success = json.loads((root / "SUCCESS.json").read_text(encoding="utf-8"))
        best = pd.read_csv(root / "best_equations.csv")
        blocks = pd.read_csv(root / "block_metrics.csv")
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BetaInterpretationContractError(f"cannot load PySR v2 artifact: {error}") from error
    if manifest.get("schema") != "hong_kong_beta_pysr/v2":
        raise BetaInterpretationContractError("PySR v2 manifest schema mismatch")
    if success.get("schema") != "hong_kong_beta_pysr_success/v2" or success.get("status") != "success" or success.get("success_written_last") is not True:
        raise BetaInterpretationContractError("PySR v2 success contract failed")
    inventory = success.get("artifact_inventory")
    if not isinstance(inventory, dict) or not inventory:
        raise BetaInterpretationContractError("PySR v2 inventory missing")
    for name, record in inventory.items():
        path = root / str(name)
        if not path.is_file() or record.get("sha256") != _hash(path) or record.get("size_bytes") != path.stat().st_size:
            raise BetaInterpretationContractError(f"PySR v2 inventory mismatch: {path}")
    if manifest.get("incidence_used_as_predictor") is not False or manifest.get("future_or_holdout_incidence_allowed") is not False:
        raise BetaInterpretationContractError("PySR v2 incidence policy failed")
    if manifest.get("forecast_claim_authorized") is not False or manifest.get("causal_claim_authorized") is not False:
        raise BetaInterpretationContractError("PySR v2 claim boundary failed")
    if manifest.get("calendar_basis_used_as_predictor") is not True:
        raise BetaInterpretationContractError("PySR v2 calendar route declaration missing")
    required_best = {"route", "strain", "target", "n", "n_predictors", "complexity", "loss", "r2_full", "equation"}
    required_blocks = {"route", "strain", "block", "start", "end", "n", "r2", "rmse"}
    if not required_best.issubset(best.columns) or not required_blocks.issubset(blocks.columns):
        raise BetaInterpretationContractError("PySR v2 result tables are incomplete")
    if set(best["route"].astype(str)) != set(ROUTES) or set(best["strain"].astype(str)) != set(STRAINS):
        raise BetaInterpretationContractError("PySR v2 route/strain coverage is incomplete")
    if len(best) != len(ROUTES) * len(STRAINS):
        raise BetaInterpretationContractError("PySR v2 best-equation row count mismatch")
    if not np.isfinite(best[["loss", "r2_full"]].to_numpy(dtype=float)).all():
        raise BetaInterpretationContractError("PySR v2 contains non-finite fit metrics")
    counts = blocks.groupby(["route", "strain"])["block"].nunique()
    if len(counts) != 6 or not (counts == 3).all():
        raise BetaInterpretationContractError("PySR v2 contiguous block metrics are incomplete")
    return {"status": "verified", "output_dir": str(root), "routes": list(ROUTES),
            "strains": list(STRAINS), "n_equations": int(len(best)),
            "r2_summary": best[["route", "strain", "r2_full", "complexity"]].to_dict(orient="records")}
