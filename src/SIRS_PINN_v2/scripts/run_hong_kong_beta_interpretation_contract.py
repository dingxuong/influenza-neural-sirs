"""Create a fail-closed beta interpretation source handoff."""
from __future__ import annotations

import argparse
from pathlib import Path

from SIRS_PINN_v2.analysis.hong_kong_beta_interpretation_contract import (
    BetaInterpretationContractError,
    build_beta_interpretation_handoff,
    verify_beta_interpretation_handoff,
    write_beta_interpretation_handoff,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--diagnostics-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = _args()
    try:
        document = build_beta_interpretation_handoff(args.run_dir, args.diagnostics_dir, args.dataset_dir)
        output = write_beta_interpretation_handoff(document, args.output_dir)
        verified = verify_beta_interpretation_handoff(output)
    except BetaInterpretationContractError as error:
        raise SystemExit(f"beta interpretation handoff failed: {error}") from error
    print(f"beta interpretation handoff verified: {verified['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
