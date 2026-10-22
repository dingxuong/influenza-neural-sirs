"""CLI for versioned Hong Kong daily/multiscale preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

from SIRS_PINN_v2.data.daily_multiscale import (
    DEFAULT_MAX_GAP_DAYS,
    preprocess_hong_kong_daily_multiscale,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build daily_multiscale_v2 environmental data, lagged 28-day exposure windows, and "
            "weekly influenza-aligned summaries without creating daily incidence."
        )
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-gap-days",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS,
        help="Maximum fully bounded internal gap filled by linear interpolation (default: 3).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = preprocess_hong_kong_daily_multiscale(
        args.raw_root,
        args.output_dir,
        overwrite=args.overwrite,
        max_gap_days=args.max_gap_days,
    )
    print(f"completed output_dir={args.output_dir.resolve()}")
    for name, path in artifacts.items():
        print(f"{name}={path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
