"""Screen descriptive weather-pattern candidates from audited Hong Kong SHAP/PySR artifacts.

This module never retrains a model, recomputes attributions, introduces incidence as
an input, or turns a fitted-model association into a causal/forecast claim.  It
creates a compact evidence ledger used to decide which pre-existing patterns merit
ALE robustness plots rather than expanding the training matrix.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping

import numpy as np
import pandas as pd


class CandidateEvidenceError(RuntimeError):
    """Raised when a candidate ledger would weaken the audited interpretation boundary."""


REQUIRED_FALSE = (
    "incidence_used_as_predictor", "future_or_holdout_incidence_allowed",
    "forecast_claim_authorized", "causal_claim_authorized",
)
STRAIN_ORDER = ("H1", "H3", "B")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _load_manifest(root: Path, expected_schema: str) -> Mapping[str, Any]:
    manifest_path = root / "manifest.json"
    success_path = root / "SUCCESS.json"
    if not manifest_path.is_file() or not success_path.is_file():
        raise CandidateEvidenceError(f"required audited artifact is incomplete: {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != expected_schema or success.get("status") != "success":
        raise CandidateEvidenceError(f"artifact schema/status mismatch: {root}")
    if any(manifest.get(key) is not False for key in REQUIRED_FALSE):
        raise CandidateEvidenceError("source artifact does not preserve the no-leakage/no-causal boundary")
    return manifest


def _label_to_symbol(label: str) -> str:
    match = re.fullmatch(r"([A-Za-z0-9_]+)_mean:L([1-4])", str(label))
    if match is None:
        raise CandidateEvidenceError(f"invalid weather-lag label: {label}")
    return f"{match.group(1)}_L{match.group(2)}"


def _pair_correlation(frame: pd.DataFrame, *, strain: str, first: str, second: str) -> float:
    subset = frame[(frame["strain"] == strain) & (frame["first_label"] == first) & (frame["second_label"] == second)]
    if len(subset) != 1:
        raise CandidateEvidenceError(f"missing correlation record for {strain}: {first} x {second}")
    value = float(subset.iloc[0]["pearson_r"])
    if not np.isfinite(value):
        raise CandidateEvidenceError("candidate correlation is non-finite")
    return value


def _stable_weather_record(frame: pd.DataFrame, strain: str) -> pd.Series:
    subset = frame[(frame["route"] == "weather_eta") & (frame["strain"] == strain) &
                   (frame["selection"] == "stable_best") & (frame["available"] == True)]
    if len(subset) != 1:
        raise CandidateEvidenceError(f"missing unique stable weather PySR record for {strain}")
    return subset.iloc[0]


def _select_per_strain(surface_pairs: pd.DataFrame) -> pd.DataFrame:
    required = {"strain", "pair_rank", "first_label", "second_label", "mean_abs_fixed_context_nonadditivity",
                "conditional_beta_range", "observed_support_fraction"}
    if not required.issubset(surface_pairs.columns):
        raise CandidateEvidenceError("surface catalog lacks required candidate fields")
    if set(surface_pairs["strain"].unique()) != set(STRAIN_ORDER) or len(surface_pairs) != 18:
        raise CandidateEvidenceError("surface catalog is not the expected 3-strain, 18-pair atlas")
    selections: list[pd.Series] = []
    for strain in STRAIN_ORDER:
        local = surface_pairs[surface_pairs["strain"] == strain].copy()
        if len(local) != 6:
            raise CandidateEvidenceError(f"missing six predeclared top-four pairs for {strain}")
        # A deterministic descriptive screen: strongest fixed-context nonadditivity,
        # with response range then support only as tie-breakers. It is not confirmatory.
        local = local.sort_values(
            ["mean_abs_fixed_context_nonadditivity", "conditional_beta_range", "observed_support_fraction", "pair_rank"],
            ascending=[False, False, False, True], kind="mergesort",
        )
        selections.append(local.iloc[0])
    return pd.DataFrame(selections).reset_index(drop=True)


def _role(*, interaction: float, beta_range: float) -> tuple[str, str]:
    """Classify report role using the selected three-strain descriptive contrast.

    The labels rank visual follow-up priority only; they are not biological effect-size
    cutoffs and never license causal language.
    """
    if interaction >= 0.015 and beta_range >= 0.10:
        return "main_text_candidate", "strongest within-strain nonadditivity with a broad fitted-beta response range"
    if interaction <= 0.001 and beta_range <= 0.02:
        return "contrast_or_appendix", "weak conditional response; retain as a negative descriptive contrast, not a mechanism claim"
    return "appendix_candidate", "descriptive pattern retained for supporting analysis only"


def build_candidate_evidence(*, atlas_dir: str | Path, pysr_dir: str | Path,
                             stability_dir: str | Path, output_dir: str | Path) -> Path:
    atlas = Path(atlas_dir).resolve(strict=True)
    pysr = Path(pysr_dir).resolve(strict=True)
    stability = Path(stability_dir).resolve(strict=True)
    out = Path(output_dir).resolve()
    if out.exists():
        raise CandidateEvidenceError(f"refusing to overwrite candidate-evidence directory: {out}")

    atlas_manifest = _load_manifest(atlas, "hong_kong_weather_shap_appendix_atlas/v1")
    pysr_manifest = _load_manifest(pysr, "hong_kong_beta_pysr/v3_mechanism_rich")
    stability_manifest = _load_manifest(stability, "hong_kong_beta_pysr/v3_candidate_stability")
    if Path(str(stability_manifest.get("source_v3"))).resolve() != pysr:
        raise CandidateEvidenceError("stability artifact is not linked to supplied PySR v3 artifact")

    ranking = pd.read_csv(atlas / "global_ranking_all.csv")
    surfaces = pd.read_csv(atlas / "surface_pair_catalog.csv")
    shap_corr = pd.read_csv(atlas / "shap_coattribution_matrix_long.csv")
    weather_corr = pd.read_csv(atlas / "weather_value_correlation_matrix_long.csv")
    stability_summary = pd.read_csv(stability / "stability_selection_summary.csv")
    if not {"selection", "route", "strain", "equation", "r2_full", "stability_score"}.issubset(stability_summary.columns):
        raise CandidateEvidenceError("PySR stability summary lacks required fields")

    selected = _select_per_strain(surfaces)
    rows: list[dict[str, Any]] = []
    for candidate_rank, pair in enumerate(selected.itertuples(index=False), start=1):
        strain = str(pair.strain); first = str(pair.first_label); second = str(pair.second_label)
        term_rows = ranking[(ranking["strain"] == strain) & (ranking["label"].isin([first, second]))].copy()
        if len(term_rows) != 2:
            raise CandidateEvidenceError(f"missing SHAP ranking rows for {strain} candidate")
        values = {str(row.label): row for row in term_rows.itertuples(index=False)}
        symbolic = _stable_weather_record(stability_summary, strain)
        equation = str(symbolic.equation)
        first_symbol, second_symbol = _label_to_symbol(first), _label_to_symbol(second)
        mentions = int(first_symbol in equation) + int(second_symbol in equation)
        role, reason = _role(interaction=float(pair.mean_abs_fixed_context_nonadditivity), beta_range=float(pair.conditional_beta_range))
        rows.append({
            "candidate_rank": candidate_rank,
            "strain": strain,
            "first_label": first, "second_label": second,
            "first_shap_rank": int(values[first].rank), "second_shap_rank": int(values[second].rank),
            "first_global_share": float(values[first].global_share), "second_global_share": float(values[second].global_share),
            "combined_global_share": float(values[first].global_share + values[second].global_share),
            "shap_coattribution_pearson_r": _pair_correlation(shap_corr, strain=strain, first=first, second=second),
            "weather_value_pearson_r": _pair_correlation(weather_corr, strain=strain, first=first, second=second),
            "mean_abs_fixed_context_nonadditivity": float(pair.mean_abs_fixed_context_nonadditivity),
            "conditional_beta_range": float(pair.conditional_beta_range),
            "observed_support_fraction": float(pair.observed_support_fraction),
            "stable_weather_pysr_r2_full": float(symbolic.r2_full),
            "stable_weather_pysr_stability_score": float(symbolic.stability_score),
            "stable_weather_pysr_formula_complexity": int(symbolic.complexity),
            "stable_weather_pysr_mentions_of_selected_pair": mentions,
            "stable_weather_pysr_equation": equation,
            "report_role": role, "screening_rationale": reason,
            "next_step": (
                "Run 1D ALE for both terms and a bounded 2D ALE for this pair before any substantive interpretation."
                if role == "main_text_candidate" else
                "Keep as a descriptive contrast in Supplementary material; do not spend new model-training budget."
            ),
        })
    ledger = pd.DataFrame(rows)
    if ledger["strain"].tolist() != list(STRAIN_ORDER):
        raise CandidateEvidenceError("candidate ledger strain ordering changed")

    out.mkdir(parents=True, exist_ok=False)
    try:
        ledger.to_csv(out / "candidate_mechanism_evidence_table.csv", index=False, encoding="utf-8", lineterminator="\n")
        lines = [
            "# Hong Kong fitted-model weather-pattern candidate screen",
            "",
            "## Purpose and boundary",
            "",
            "This is an **exploratory fitted-model evidence ledger**, not causal, intervention, or forecast validation. It only joins already-audited SHAP, fixed-context conditional-surface, and checkpoint-only PySR-surrogate artifacts. Incidence is not used as a predictor, and no low-incidence weeks are excluded.",
            "",
            "## Deterministic descriptive screen",
            "",
            "For each strain, the ledger selects the one pair with the largest mean absolute fixed-context nonadditivity among the six predeclared pairs from its top-four mean-|SHAP| terms. Conditional beta range and observed-support fraction are tie-breakers only. This rule prioritizes visualization follow-up; it is not a confirmatory statistical test or a biological threshold.",
            "",
            "| Strain | Selected fitted-model pair | SHAP ranks | Surface range | Mean absolute nonadditivity | Support | PySR R² | PySR pair mentions | Reporting decision |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in ledger.itertuples(index=False):
            lines.append(
                f"| {row.strain} | {row.first_label} × {row.second_label} | {row.first_shap_rank}, {row.second_shap_rank} | "
                f"{row.conditional_beta_range:.4f} | {row.mean_abs_fixed_context_nonadditivity:.4f} | "
                f"{row.observed_support_fraction:.3f} | {row.stable_weather_pysr_r2_full:.3f} | "
                f"{row.stable_weather_pysr_mentions_of_selected_pair}/2 | {row.report_role} |")
        lines.extend([
            "",
            "## Decision",
            "",
            "1. **Main-text candidate 1 — H1: UV index (Wk-3) × absolute humidity (Wk-3).** This pair combines rank-1/rank-2 global SHAP terms, a broad conditional fitted-beta range, and high evaluated-support coverage. The stable weather surrogate mentions UV index (Wk-3), but not absolute humidity (Wk-3); therefore the symbolic result is only partial cross-method support.",
            "2. **Main-text candidate 2 — H3: UV index (Wk-1) × absolute humidity (Wk-1).** It has the largest selected conditional nonadditivity and a broad fitted-beta range. Its weather-only PySR surrogate has modest reconstruction fidelity and does not reproduce the exact pair, so it should be described as a model-internal conditional pattern requiring robustness checking, not a confirmed mechanism.",
            "3. **B: temperature (Wk-2) × RSP (Wk-2).** It is retained as a weak-response descriptive contrast. Its surface range and nonadditivity are much smaller, so it should not be promoted as a main-text meteorological mechanism simply to balance strain coverage.",
            "",
            "## What to add next — focused, not another training matrix",
            "",
            "- Build **1D ALE** curves for the four terms entering the two main-text candidates: H1 UV index (Wk-3), H1 absolute humidity (Wk-3), H3 UV index (Wk-1), and H3 absolute humidity (Wk-1).",
            "- Build **2D ALE** only for the two selected candidate pairs, with an empirical joint-support mask and a source-data CSV. Keep the current conditional surfaces as model-sensitivity displays, not as the primary evidence under correlated weather predictors.",
            "- Add one compact cross-method table: SHAP rank/share, ALE shape summary, conditional-surface support/range, and stable-PySR fidelity/term overlap. If ALE and the conditional surface disagree, report the discordance rather than choosing the more attractive plot.",
            "- Do **not** run another PINN training matrix or a larger PySR search at this stage. That would add computation without resolving the central correlated-predictor interpretability risk.",
            "",
            "## Required wording",
            "",
            "Use: *fitted-model attribution*, *conditional fitted-model response*, *candidate meteorological pattern*, and *symbolic surrogate*. Do not use causal-effect, intervention-effect, population-response, or forecast-validation language.",
        ])
        (out / "candidate_mechanism_screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest = {
            "schema": "hong_kong_weather_candidate_evidence/v1", "created_at_utc": _utc(),
            "scope": "exploratory three-strain fitted-model candidate screen over audited Hong Kong pre-2020 artifacts",
            "candidate_rule": "per strain: maximum mean absolute fixed-context nonadditivity among six predeclared top-four SHAP pairs; range/support are deterministic tie-breakers",
            "incidence_used_as_predictor": False, "future_or_holdout_incidence_allowed": False,
            "forecast_claim_authorized": False, "causal_claim_authorized": False,
            "selection_is_confirmatory": False,
            "interpretation": "Descriptive screening for ALE robustness priority; not causal evidence or forecast validation.",
            "source_artifacts": {
                "atlas": {"path": str(atlas), "sha256": _hash(atlas / "SUCCESS.json")},
                "pysr_v3": {"path": str(pysr), "sha256": _hash(pysr / "SUCCESS.json")},
                "pysr_stability": {"path": str(stability), "sha256": _hash(stability / "SUCCESS.json")},
            },
            "files": ["candidate_mechanism_evidence_table.csv", "candidate_mechanism_screening.md"],
        }
        _json(out / "manifest.json", manifest)
        inventory = {path.name: {"sha256": _hash(path), "size_bytes": path.stat().st_size}
                     for path in sorted(out.iterdir()) if path.is_file() and path.name != "SUCCESS.json"}
        _json(out / "SUCCESS.json", {"schema": "hong_kong_weather_candidate_evidence_success/v1", "status": "success",
                                       "success_written_last": True, "completed_at_utc": _utc(), "artifact_inventory": inventory})
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--pysr-dir", type=Path, required=True)
    parser.add_argument("--stability-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_candidate_evidence(**vars(args))
    print(f"Hong Kong fitted-model candidate evidence completed: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
