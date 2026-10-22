"""Generate auditable weather-only attribution from a validated Hong Kong beta handoff."""
from __future__ import annotations

import argparse
from pathlib import Path

from SIRS_PINN_v2.analysis.hong_kong_beta_attribution import build_attribution
from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--diagnostics-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--handoff-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    try:
        output = build_attribution(
            run_dir=args.run_dir,
            diagnostics_dir=args.diagnostics_dir,
            dataset_dir=args.dataset_dir,
            handoff_dir=args.handoff_dir,
            output_dir=args.output_dir,
            steps=args.steps,
        )
    except BetaInterpretationContractError as error:
        raise SystemExit(f"Hong Kong beta attribution failed closed: {error}") from error
    print(f"Hong Kong beta attribution completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
