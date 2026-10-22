"""Standard-library tests for the public CLI; no training or third-party data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]

class EntryPointTests(unittest.TestCase):
    def run_cli(self, *arguments):
        result = subprocess.run([sys.executable, "-B", *arguments], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_training_help(self):
        self.assertIn("--artifact-dir", self.run_cli("scripts/train.py", "--help"))

    def test_training_configuration_is_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = self.run_cli("scripts/train.py", "--artifact-dir", str(Path(directory)/"data"), "--output-dir", str(Path(directory)/"new_run"), "--show-command")
            command = json.loads(raw)["command"]
            self.assertIn("--epochs", command)
            self.assertEqual(command[command.index("--epochs")+1], "1200")
            self.assertEqual(command[command.index("--model-variant")+1], "weather_attention_calendar_m1")
            self.assertFalse((Path(directory)/"new_run").exists())

    def test_preprocessing_arguments_are_forwarded(self):
        command = json.loads(self.run_cli("scripts/preprocess.py", "--raw-root", "raw", "--output-dir", "processed", "--show-command"))["command"]
        self.assertEqual(command[-4:], ["--raw-root", "raw", "--output-dir", "processed"])

    def test_analysis_arguments_are_forwarded(self):
        command = json.loads(self.run_cli("scripts/analyse.py", "shap", "--run-dir", "saved", "--show-command"))["command"]
        self.assertIn("SIRS_PINN_v2.scripts.run_hong_kong_beta_shap", command)
        self.assertEqual(command[-2:], ["--run-dir", "saved"])

    def test_analysis_help(self):
        self.assertIn("compare-weather", self.run_cli("scripts/analyse.py", "--help"))

if __name__ == "__main__":
    unittest.main()
