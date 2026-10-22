"""Development-only multiple-shooting helpers for hard-RK4 stabilization.

This module deliberately does not replace the project's formal evaluator.  It
provides shorter differentiable shooting segments during optimization while
binding every experiment to a mandatory, full-horizon single-shooting
re-evaluation from one initial state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Sequence

import torch

from SIRS_PINN_v2.models.hard_rk4 import integrate_sirs, rk4_week_step


class MultipleShootingAuxError(ValueError):
    """Raised when a development auxiliary would weaken the frozen protocol."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MultipleShootingSpec:
    segment_weeks: int = 52
    continuity_weight: float = 1.0
    state_floor: float = 1e-8
    anchor_strategy: str = "latent_state_only"
    development_realization: str = "synthetic_noise_seed_2027"
    final_evaluation_mode: str = "full_single_shooting_from_initial_state"
    lowers_formal_physics_gate: bool = False

    def validate(self) -> "MultipleShootingSpec":
        if isinstance(self.segment_weeks, bool) or self.segment_weeks <= 0:
            raise MultipleShootingAuxError("segment_weeks must be a positive integer")
        if not isinstance(self.segment_weeks, int):
            raise MultipleShootingAuxError("segment_weeks must be an integer")
        if not (self.continuity_weight >= 0.0):
            raise MultipleShootingAuxError("continuity_weight must be non-negative")
        if not (0.0 <= self.state_floor < 1.0 / 3.0):
            raise MultipleShootingAuxError("state_floor must be in [0, 1/3)")
        if self.anchor_strategy not in {"latent_state_only", "train_prefix_only"}:
            raise MultipleShootingAuxError(
                "anchor_strategy must not use future/holdout outcomes"
            )
        if self.final_evaluation_mode != "full_single_shooting_from_initial_state":
            raise MultipleShootingAuxError(
                "formal evaluation must be full single-shooting from one initial state"
            )
        if self.lowers_formal_physics_gate:
            raise MultipleShootingAuxError("multiple shooting may not lower the formal physics gate")
        if not self.development_realization:
            raise MultipleShootingAuxError("development_realization is required")
        return self

    def contract(self) -> dict[str, Any]:
        self.validate()
        payload = {
            "schema": "multiple_shooting_aux_contract/v1",
            "role": "development_optimization_auxiliary_only",
            "statistical_unit": "synthetic_noise_realization",
            "spec": asdict(self),
            "prohibitions": {
                "beta_truth_in_training_or_selection": True,
                "future_or_holdout_incidence_state_anchors": True,
                "formal_multiple_shooting_evaluation": True,
                "physics_threshold_relaxation": True,
            },
            "required_final_checks": [
                "full_single_shooting_from_initial_state",
                "original_incidence_performance_policy",
                "original_hard_rk4_physics_policy",
            ],
        }
        payload["contract_sha256"] = _sha256(payload)
        return payload


def segment_boundaries(n_weeks: int, segment_weeks: int) -> tuple[tuple[int, int], ...]:
    if isinstance(n_weeks, bool) or not isinstance(n_weeks, int) or n_weeks <= 0:
        raise MultipleShootingAuxError("n_weeks must be a positive integer")
    if isinstance(segment_weeks, bool) or not isinstance(segment_weeks, int) or segment_weeks <= 0:
        raise MultipleShootingAuxError("segment_weeks must be a positive integer")
    boundaries = tuple(
        (start, min(start + segment_weeks, n_weeks))
        for start in range(0, n_weeks, segment_weeks)
    )
    if boundaries[0][0] != 0 or boundaries[-1][1] != n_weeks:
        raise AssertionError("internal boundary coverage failure")
    if any(left[1] != right[0] for left, right in zip(boundaries, boundaries[1:])):
        raise AssertionError("internal non-contiguous boundaries")
    return boundaries


def bounded_segment_states(logits: torch.Tensor, state_floor: float = 1e-8) -> torch.Tensor:
    """Map ``(..., 3 strains, 3 compartments)`` logits to project state order."""
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise MultipleShootingAuxError("logits must be a floating torch tensor")
    if logits.ndim < 2 or logits.shape[-2:] != (3, 3):
        raise MultipleShootingAuxError("logits must end with shape (3 strains, 3 compartments)")
    if not bool(torch.isfinite(logits).all()):
        raise MultipleShootingAuxError("logits must be finite")
    if not (0.0 <= float(state_floor) < 1.0 / 3.0):
        raise MultipleShootingAuxError("state_floor must be in [0, 1/3)")
    proportions = torch.softmax(logits, dim=-1)
    if state_floor:
        proportions = float(state_floor) + (1.0 - 3.0 * float(state_floor)) * proportions
    susceptible = proportions[..., :, 0]
    infectious = proportions[..., :, 1]
    recovered = proportions[..., :, 2]
    return torch.cat((susceptible, infectious, recovered), dim=-1)


def validate_anchor_indices(
    anchor_indices: Sequence[int], *, training_end_exclusive: int, holdout_start: int | None = None
) -> tuple[int, ...]:
    """Fail closed if a state anchor touches future/holdout outcomes."""
    if training_end_exclusive <= 0:
        raise MultipleShootingAuxError("training_end_exclusive must be positive")
    result: list[int] = []
    for value in anchor_indices:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise MultipleShootingAuxError("anchor indices must be non-negative integers")
        if value >= training_end_exclusive:
            raise MultipleShootingAuxError("anchor index uses future data beyond the training segment")
        if holdout_start is not None and value >= holdout_start:
            raise MultipleShootingAuxError("anchor index enters the holdout segment")
        result.append(value)
    if len(set(result)) != len(result):
        raise MultipleShootingAuxError("anchor indices must be unique")
    return tuple(result)


def continuity_penalty(
    previous_terminals: torch.Tensor, next_initial_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(previous_terminals, torch.Tensor) or not isinstance(next_initial_states, torch.Tensor):
        raise MultipleShootingAuxError("continuity inputs must be torch tensors")
    if previous_terminals.shape != next_initial_states.shape or previous_terminals.ndim != 2 or previous_terminals.shape[-1] != 9:
        raise MultipleShootingAuxError("continuity inputs must have matching shape (n_boundaries, 9)")
    if previous_terminals.device != next_initial_states.device or previous_terminals.dtype != next_initial_states.dtype:
        raise MultipleShootingAuxError("continuity inputs must share device and dtype")
    if not bool(torch.isfinite(previous_terminals).all() and torch.isfinite(next_initial_states).all()):
        raise MultipleShootingAuxError("continuity inputs must be finite")
    squared = (previous_terminals - next_initial_states) ** 2
    per_boundary = squared.mean(dim=-1)
    total = per_boundary.mean() if per_boundary.numel() else squared.new_zeros(())
    return total, per_boundary


def integrate_multiple_shooting(
    beta_week: torch.Tensor,
    initial_state: torch.Tensor,
    internal_state_logits: torch.Tensor,
    gamma: float | torch.Tensor,
    omega: float | torch.Tensor,
    spec: MultipleShootingSpec,
    *,
    competition_kappa: float | torch.Tensor = 0.0,
) -> dict[str, Any]:
    """Integrate development segments and return a differentiable continuity loss.

    ``internal_state_logits`` has one row per boundary (number of segments minus
    one).  It is learned without directly ingesting outcome values.
    """
    spec.validate()
    if not isinstance(beta_week, torch.Tensor) or beta_week.ndim != 2 or beta_week.shape[1] != 3:
        raise MultipleShootingAuxError("beta_week must have shape (T, 3)")
    if not beta_week.is_floating_point() or not bool(torch.isfinite(beta_week).all()):
        raise MultipleShootingAuxError("beta_week must be finite and floating")
    if initial_state.shape != (9,) or initial_state.device != beta_week.device or initial_state.dtype != beta_week.dtype:
        raise MultipleShootingAuxError("initial_state must have shape (9,) and share beta device/dtype")
    if not bool(torch.isfinite(initial_state).all()) or bool((initial_state < 0).any()):
        raise MultipleShootingAuxError("initial_state must be finite and non-negative")

    bounds = segment_boundaries(int(beta_week.shape[0]), spec.segment_weeks)
    expected_internal = max(len(bounds) - 1, 0)
    if internal_state_logits.shape != (expected_internal, 3, 3):
        raise MultipleShootingAuxError(
            f"internal_state_logits must have shape ({expected_internal}, 3, 3)"
        )
    if internal_state_logits.device != beta_week.device or internal_state_logits.dtype != beta_week.dtype:
        raise MultipleShootingAuxError("internal_state_logits must share beta device/dtype")
    learned_starts = bounded_segment_states(internal_state_logits, spec.state_floor)

    starts = [initial_state]
    if expected_internal:
        starts.extend(learned_starts.unbind(dim=0))
    # Independent segments have no state dependence on one another during the
    # auxiliary optimization.  Advance all segments that share a relative week
    # in one batched call.  This is mathematically identical to the previous
    # per-segment loop: each member still receives seven daily RK4 substeps and
    # the final formal audit remains the unbatched full single-shooting path.
    segment_state_lists: list[list[torch.Tensor]] = [[] for _ in bounds]
    current_states: list[torch.Tensor] = list(starts)
    max_segment_weeks = max(end - start for start, end in bounds)
    for relative_week in range(max_segment_weeks):
        active = [
            index for index, (start, end) in enumerate(bounds)
            if start + relative_week < end
        ]
        active_states = torch.stack([current_states[index] for index in active], dim=0)
        active_betas = torch.stack(
            [beta_week[bounds[index][0] + relative_week] for index in active], dim=0
        )
        advanced = rk4_week_step(
            active_states, active_betas, gamma, omega, competition_kappa=competition_kappa
        )
        for batch_index, segment_index in enumerate(active):
            segment_state_lists[segment_index].append(current_states[segment_index])
            current_states[segment_index] = advanced[batch_index]

    trajectories = [torch.stack(states, dim=0) for states in segment_state_lists]
    terminals = current_states

    if expected_internal:
        previous = torch.stack(terminals[:-1], dim=0)
        next_states = torch.stack(starts[1:], dim=0)
        continuity, per_boundary = continuity_penalty(previous, next_states)
    else:
        continuity = beta_week.new_zeros(())
        per_boundary = beta_week.new_empty((0,))
    return {
        "boundaries": bounds,
        "segment_states": tuple(trajectories),
        "segment_terminals": torch.stack(terminals, dim=0),
        "segment_initial_states": torch.stack(starts, dim=0),
        "continuity_loss": continuity * float(spec.continuity_weight),
        "unweighted_continuity_loss": continuity,
        "per_boundary_continuity_loss": per_boundary,
        "contract": spec.contract(),
    }


def require_formal_single_shooting(
    contract: dict[str, Any], *, evaluation_mode: str, physics_policy_unchanged: bool
) -> None:
    expected_hash = contract.get("contract_sha256")
    unsigned = {key: value for key, value in contract.items() if key != "contract_sha256"}
    if not isinstance(expected_hash, str) or _sha256(unsigned) != expected_hash:
        raise MultipleShootingAuxError("multiple-shooting contract hash mismatch")
    if evaluation_mode != "full_single_shooting_from_initial_state":
        raise MultipleShootingAuxError("formal candidate must be re-evaluated by full single-shooting")
    if not physics_policy_unchanged:
        raise MultipleShootingAuxError("formal physics policy must remain unchanged")
