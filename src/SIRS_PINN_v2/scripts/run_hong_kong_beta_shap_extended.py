"""Run the versioned extended SHAP diagnostics for the frozen Hong Kong handoff."""
from __future__ import annotations

import argparse
from pathlib import Path

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import BetaInterpretationContractError
from SIRS_PINN_v2.analysis.hong_kong_beta_shap_extended import build_extended_shap_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--diagnostics-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--handoff-dir", required=True, type=Path)
    parser.add_argument("--shap-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--matrix-k", type=int, default=8)
    parser.add_argument("--surface-grid-size", type=int, default=25)
    parser.add_argument("--local-radius", type=int, default=20)
    args = parser.parse_args()
    try:
        output = build_extended_shap_artifact(
            run_dir=args.run_dir, diagnostics_dir=args.diagnostics_dir,
            dataset_dir=args.dataset_dir, handoff_dir=args.handoff_dir,
            shap_dir=args.shap_dir, output_dir=args.output_dir,
            top_k=args.top_k, matrix_k=args.matrix_k,
            surface_grid_size=args.surface_grid_size, local_radius=args.local_radius,
        )
    except BetaInterpretationContractError as error:
        raise SystemExit(f"Hong Kong extended SHAP failed closed: {error}") from error
    print(f"Hong Kong extended SHAP completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
