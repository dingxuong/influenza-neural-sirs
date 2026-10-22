"""Fit the primary neural SIRS model using an explicit data directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from _entrypoints import ROOT, dispatch

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/primary.json")
    parser.add_argument("--show-command", action="store_true", help="Print the command without importing numerical dependencies or training.")
    parser.add_argument("--dry-run", action="store_true", help="Forward the historical runner's dry-run option; numerical dependencies are still needed.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Select an output directory that does not already exist.")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    arguments = ["--artifact-dir", str(args.artifact_dir.resolve()), "--output-dir", str(output)]
    for key, value in config.items():
        arguments.extend(["--" + key.replace("_", "-"), str(value)])
    if args.dry_run:
        arguments.append("--dry-run")
    return dispatch("SIRS_PINN_v2.scripts.run_hong_kong_multiple_shooting_reconstruction", arguments, args.show_command)

if __name__ == "__main__":
    raise SystemExit(main())
