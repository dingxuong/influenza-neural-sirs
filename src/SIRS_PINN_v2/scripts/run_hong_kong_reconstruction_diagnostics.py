"""Build immutable post-fit diagnostics for a completed Hong Kong reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from SIRS_PINN_v2.analysis.hong_kong_reconstruction_diagnostics import (
    build_reconstruction_diagnostics,
    verify_reconstruction_diagnostics,
    write_reconstruction_diagnostics,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="completed reconstruction directory with _SUCCESS.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="new immutable diagnostics directory")
    parser.add_argument("--verify-only", action="store_true", help="verify an already-written diagnostic directory")
    args = parser.parse_args()
    if args.verify_only:
        result = verify_reconstruction_diagnostics(args.output_dir)
    else:
        document = build_reconstruction_diagnostics(args.run_dir)
        write_reconstruction_diagnostics(document, args.output_dir)
        result = verify_reconstruction_diagnostics(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
