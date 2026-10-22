"""Run a named comparison, interpretation or benchmark workflow."""
from __future__ import annotations
import argparse
from _entrypoints import dispatch

TASKS = {'compare-weather': 'SIRS_PINN_v2.scripts.run_hong_kong_weather_capacity_controls', 'compare-pooling': 'SIRS_PINN_v2.scripts.run_hong_kong_matched_baselines', 'compare-rates': 'SIRS_PINN_v2.scripts.run_hong_kong_free_beta_comparator', 'diagnostics': 'SIRS_PINN_v2.scripts.run_hong_kong_reconstruction_diagnostics', 'interpretation-inputs': 'SIRS_PINN_v2.scripts.run_hong_kong_beta_interpretation_contract', 'attribution': 'SIRS_PINN_v2.scripts.run_hong_kong_beta_attribution', 'shap': 'SIRS_PINN_v2.scripts.run_hong_kong_beta_shap', 'shap-surfaces': 'SIRS_PINN_v2.scripts.run_hong_kong_beta_shap_extended', 'ale': 'SIRS_PINN_v2.scripts.run_hong_kong_weather_ale', 'surface-atlas': 'SIRS_PINN_v2.scripts.run_hong_kong_shap_appendix_atlas', 'response-summary': 'SIRS_PINN_v2.scripts.run_hong_kong_weather_candidate_evidence', 'symbolic': 'SIRS_PINN_v2.scripts.run_hong_kong_beta_pysr_v3', 'verify-symbolic': 'SIRS_PINN_v2.scripts.verify_hong_kong_beta_pysr_v3', 'integrated-summary': 'SIRS_PINN_v2.scripts.run_hong_kong_integrated_results', 'benchmark-attention': 'SIRS_PINN_v2.analysis.run_daily_attention_benchmark_resumable', 'benchmark-lag-basis': 'SIRS_PINN_v2.analysis.run_daily_dlb_fair_benchmark', 'summarize-rates': 'SIRS_PINN_v2.analysis.aggregate_hong_kong_gamma_omega_sensitivity', 'summarize-history': 'SIRS_PINN_v2.analysis.aggregate_hong_kong_history_multiseed_sensitivity', 'summarize-seeds': 'SIRS_PINN_v2.analysis.aggregate_hong_kong_m1_multiseed_stability', 'summarize-competition': 'SIRS_PINN_v2.analysis.aggregate_hong_kong_m2_shared_competition', 'summarize-baselines': 'SIRS_PINN_v2.analysis.aggregate_hong_kong_matched_baselines'}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use TASK --help for the underlying analysis arguments; --show-command prints dispatch without executing it.")
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = list(args.arguments)
    show_command = "--show-command" in arguments
    arguments = [value for value in arguments if value != "--show-command"]
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    return dispatch(TASKS[args.task], arguments, show_command)

if __name__ == "__main__":
    raise SystemExit(main())
