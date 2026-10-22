"""Audit a completed Hong Kong mechanism-rich PySR v3 artifact."""
from __future__ import annotations
import argparse
import json
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3_audit import verify_pysr_v3_artifact
from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError

parser = argparse.ArgumentParser()
parser.add_argument("root")
args = parser.parse_args()
try:
    print(json.dumps(verify_pysr_v3_artifact(args.root), ensure_ascii=False, indent=2))
except BetaInterpretationContractError as error:
    raise SystemExit(f"PySR v3 audit failed closed: {error}") from error
