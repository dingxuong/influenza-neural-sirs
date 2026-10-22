"""Build processed inputs from locally acquired source data."""
from __future__ import annotations
import argparse
from _entrypoints import dispatch

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--show-command", action="store_true")
    options, arguments = parser.parse_known_args()
    return dispatch("SIRS_PINN_v2.scripts.run_preprocess_daily_multiscale", arguments, options.show_command)

if __name__ == "__main__":
    raise SystemExit(main())
