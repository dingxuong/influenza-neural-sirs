"""Shared command dispatch for manuscript workflows."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]

def dispatch(module: str, arguments: list[str], show_command: bool = False) -> int:
    command = [sys.executable, "-B", "-m", module, *arguments]
    if show_command:
        print(json.dumps({"command": command, "cwd": str(ROOT), "pythonpath": str(ROOT / "src")}, indent=2))
        return 0
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.call(command, cwd=ROOT, env=env)
