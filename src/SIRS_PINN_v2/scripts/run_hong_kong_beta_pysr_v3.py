"""Run the independent mechanism-rich Hong Kong PySR v3 comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError
from SIRS_PINN_v2.analysis.hong_kong_beta_pysr_v3 import (
    MAXSIZE, NITERATIONS, POPULATIONS, build_pysr_v3_artifact,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--diagnostics-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--handoff-dir", required=True, type=Path)
    parser.add_argument("--shap-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--niterations", type=int, default=NITERATIONS)
    parser.add_argument("--populations", type=int, default=POPULATIONS)
    parser.add_argument("--maxsize", type=int, default=MAXSIZE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        output = build_pysr_v3_artifact(
            run_dir=args.run_dir, diagnostics_dir=args.diagnostics_dir, dataset_dir=args.dataset_dir,
            handoff_dir=args.handoff_dir, shap_dir=args.shap_dir, output_dir=args.output_dir,
            niterations=args.niterations, populations=args.populations, maxsize=args.maxsize, seed=args.seed,
        )
    except BetaInterpretationContractError as error:
        raise SystemExit(f"Hong Kong PySR v3 failed closed: {error}") from error
    print(f"Hong Kong PySR v3 completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
