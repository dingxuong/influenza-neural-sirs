"""Hard-RK4 multiple-shooting reconstruction of one observed trajectory.

A shared beta network and bounded latent segment starts are fitted to the
observations. Each segment uses the hard-RK4 solver. The full-horizon
single-shooting rollout is saved as a diagnostic; the objective uses the
segmented reconstruction. This is an in-sample analysis and does not establish
out-of-sample forecasting performance.

The rolling-origin production trainer is maintained in a separate module.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import os
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from SIRS_PINN_v2.models.hard_rk4 import integrate_sirs, predict_incidence, rk4_week_step
from SIRS_PINN_v2.training.multiple_shooting_aux import (
    MultipleShootingSpec,
    bounded_segment_states,
    integrate_multiple_shooting,
    require_formal_single_shooting,
)


SCHEMA_VERSION = "hard_rk4_multiple_shooting_reconstruction/v3"
BETA_OUTPUT_CONTRACT_LEGACY = "legacy_physical_beta_temperature_softplus_v1"
BETA_OUTPUT_CONTRACT_RAW_LOGIT = "raw_beta_logits_softplus_v2"
STRAINS = ("H1", "H3", "B")
# These are the unchanged formal hard-RK4 gates used by the production
# protocol.  Multiple shooting may shorten optimization segments, but it may
# never relax the physical requirements for either segmented reconstruction or
# the mandatory global single-shooting diagnostic.
FORMAL_PHYSICS_GATES = {
    "max_mass_error": 5.0e-6,
    "minimum_state": -6.0e-5,
    "max_one_week_defect": 2.0e-6,
}


class MultipleShootingReconstructionError(ValueError):
    """Raised when a reconstruction request is incompatible with this protocol."""


@dataclass(frozen=True)
class MultipleShootingReconstructionConfig:
    """Locked optimization policy for one observed, contiguous trajectory.

    ``rho`` is fixed in this primary reconstruction.  A separate, versioned
    sensitivity run is required before making a bounded-rho claim.  The loss is
    variance-normalized across strains so H1/H3/B contribute comparably despite
    their different surveillance scales.
    """

    epochs: int = 1500
    learning_rate: float = 1.0e-3
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    hidden_dim: int = 64
    num_heads: int = 1
    attention_dropout: float = 0.0
    gamma: float = 1.0 / 3.0
    omega: float = 1.0 / 180.0
    # M1 is exact at kappa=0. M2 uses one externally fixed, shared rate across
    # all ordered heterologous strain pairs; it is a structural comparator, not
    # an identified immune-network parameter.
    dynamics_variant: str = "independent_sirs"
    competition_kappa: float = 0.0
    rho: float = 1.62
    observation_operator: str = "point_prevalence"
    segment_weeks: int = 26
    continuity_weight: float = 1.0
    state_floor: float = 1.0e-8
    beta_smoothness_weight: float = 0.0
    state_bounds_weight: float = 1.0
    variance_floor_fraction: float = 0.01
    beta_positive_temperature: float = 1.0e-2
    beta_output_contract: str = BETA_OUTPUT_CONTRACT_LEGACY
    optimization_seed: int = 0
    deterministic_algorithms: bool = True
    checkpoint_selection: str = "best_reconstruction_loss"
    patience: int | None = 350
    min_delta: float = 0.0
    optimize_initial_state: bool = True

    def validate(self) -> "MultipleShootingReconstructionConfig":
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            raise MultipleShootingReconstructionError("epochs must be a positive integer")
        if isinstance(self.segment_weeks, bool) or not isinstance(self.segment_weeks, int) or self.segment_weeks <= 0:
            raise MultipleShootingReconstructionError("segment_weeks must be a positive integer")
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int) or self.hidden_dim <= 0:
            raise MultipleShootingReconstructionError("hidden_dim must be a positive integer")
        if isinstance(self.num_heads, bool) or not isinstance(self.num_heads, int) or self.num_heads <= 0:
            raise MultipleShootingReconstructionError("num_heads must be a positive integer")
        if self.hidden_dim % self.num_heads:
            raise MultipleShootingReconstructionError("hidden_dim must be divisible by num_heads")
        if isinstance(self.optimization_seed, bool) or not isinstance(self.optimization_seed, int) or self.optimization_seed < 0:
            raise MultipleShootingReconstructionError("optimization_seed must be a non-negative integer")
        for name in (
            "learning_rate", "grad_clip_norm", "gamma", "omega", "rho",
            "continuity_weight", "state_floor", "beta_smoothness_weight",
            "state_bounds_weight", "variance_floor_fraction", "beta_positive_temperature", "min_delta",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise MultipleShootingReconstructionError(f"{name} must be a finite real scalar")
        if self.learning_rate <= 0 or self.grad_clip_norm <= 0 or self.gamma <= 0 or self.rho <= 0:
            raise MultipleShootingReconstructionError("learning_rate, grad_clip_norm, gamma, and rho must be positive")
        if self.omega < 0 or self.continuity_weight < 0 or self.beta_smoothness_weight < 0 or self.state_bounds_weight < 0:
            raise MultipleShootingReconstructionError("regularization weights and omega must be non-negative")
        if self.dynamics_variant not in {"independent_sirs", "shared_heterologous_competition"}:
            raise MultipleShootingReconstructionError(
                "dynamics_variant must be independent_sirs or shared_heterologous_competition"
            )
        if isinstance(self.competition_kappa, bool) or not isinstance(self.competition_kappa, (int, float)) or not math.isfinite(float(self.competition_kappa)):
            raise MultipleShootingReconstructionError("competition_kappa must be a finite non-negative per-day rate")
        if not 0.0 <= float(self.competition_kappa) <= 1.0:
            raise MultipleShootingReconstructionError(
                "competition_kappa must lie in [0, 1] per day under the M2 comparator contract"
            )
        if self.dynamics_variant == "independent_sirs" and float(self.competition_kappa) != 0.0:
            raise MultipleShootingReconstructionError("independent_sirs requires competition_kappa=0")
        if self.dynamics_variant == "shared_heterologous_competition" and float(self.competition_kappa) <= 0.0:
            raise MultipleShootingReconstructionError(
                "shared_heterologous_competition requires competition_kappa>0"
            )
        if not 0 <= self.state_floor < 1.0 / 3.0:
            raise MultipleShootingReconstructionError("state_floor must be in [0, 1/3)")
        if self.variance_floor_fraction <= 0:
            raise MultipleShootingReconstructionError("variance_floor_fraction must be positive")
        if not 0 <= self.attention_dropout < 1:
            raise MultipleShootingReconstructionError("attention_dropout must lie in [0, 1)")
        if self.observation_operator != "point_prevalence":
            raise MultipleShootingReconstructionError(
                "v1 reconstruction is locked to point_prevalence; cumulative-flow is a separate protocol"
            )
        if self.beta_output_contract not in {
            BETA_OUTPUT_CONTRACT_LEGACY, BETA_OUTPUT_CONTRACT_RAW_LOGIT
        }:
            raise MultipleShootingReconstructionError("unrecognized beta_output_contract")
        if self.checkpoint_selection != "best_reconstruction_loss":
            raise MultipleShootingReconstructionError("checkpoint selection must be best_reconstruction_loss")
        if self.patience is not None and (
            isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience <= 0
        ):
            raise MultipleShootingReconstructionError("patience must be a positive integer or None")
        return self


@dataclass
class MultipleShootingReconstructionResult:
    model: nn.Module
    initial_state: torch.Tensor
    initial_state_logits: torch.Tensor
    internal_state_logits: torch.nn.Parameter
    states: torch.Tensor
    terminal_states: torch.Tensor
    incidence: torch.Tensor
    betas: torch.Tensor
    attention: Any
    continuity_loss: torch.Tensor
    unweighted_continuity_loss: torch.Tensor
    per_boundary_continuity_loss: torch.Tensor
    history: list[dict[str, float]]
    best_epoch: int
    last_epoch: int
    best_metric: float
    reconstruction_physics: Mapping[str, float]
    single_shooting: Mapping[str, Any]
    contract: Mapping[str, Any]


def _seed_everything(seed: int, deterministic: bool) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _validate_tensor(name: str, value: Any, *, ndim: int, shape_tail: tuple[int, ...]) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if not tensor.is_floating_point() or tensor.ndim != ndim or tuple(tensor.shape[-len(shape_tail):]) != shape_tail:
        raise MultipleShootingReconstructionError(
            f"{name} must be a floating tensor with shape (T,{','.join(map(str, shape_tail))}), got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] < 2 or not bool(torch.isfinite(tensor).all()):
        raise MultipleShootingReconstructionError(f"{name} must have at least two finite rows")
    return tensor


def _initialize_internal_state_logits(initial_logits: torch.Tensor, n_segments: int) -> torch.Tensor:
    """Initialize all latent segment starts from the sole allowed first-week state.

    Multiple shooting keeps internal starts trainable, but zero logits imply an
    unphysical one-third S/I/R state at every later boundary.  That creates an
    artificial outbreak before optimisation can learn the latent starts.  We
    instead copy the feasible state derived from the first observed training
    week.  No boundary, future, or holdout incidence is read here.
    """
    if initial_logits.shape != (3, 3):
        raise MultipleShootingReconstructionError("initial_logits must have shape (3, 3)")
    if isinstance(n_segments, bool) or not isinstance(n_segments, int) or n_segments <= 0:
        raise MultipleShootingReconstructionError("n_segments must be a positive integer")
    return initial_logits.detach().clone().unsqueeze(0).expand(n_segments - 1, -1, -1).clone()
def _state_logits_from_state(state: torch.Tensor, state_floor: float) -> torch.Tensor:
    if state.shape != (9,) or not bool(torch.isfinite(state).all()) or bool((state <= 0).any()):
        raise MultipleShootingReconstructionError("initial_state_guess must contain nine finite strictly positive values")
    props = torch.stack((state[0:3], state[3:6], state[6:9]), dim=-1)
    masses = props.sum(dim=-1, keepdim=True)
    if not torch.allclose(masses, torch.ones_like(masses), atol=1.0e-5, rtol=0.0):
        raise MultipleShootingReconstructionError("initial_state_guess must conserve mass per strain")
    # The floor transform reserves 3*floor probability mass per strain.
    if state_floor:
        props = (props - state_floor) / (1.0 - 3.0 * state_floor)
        if bool((props <= 0).any()):
            raise MultipleShootingReconstructionError("state_floor exceeds a supplied initial compartment")
    return torch.log(props)


def _safe_variance_scale(target: torch.Tensor, fraction: float) -> torch.Tensor:
    sd = target.detach().std(dim=0, unbiased=False)
    amplitude = target.detach().abs().amax(dim=0)
    floor = torch.clamp(amplitude.max() * float(fraction), min=torch.finfo(target.dtype).eps)
    return torch.maximum(sd, floor.expand_as(sd))


def _incidence_loss(prediction: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    per_strain = (prediction - target).square().mean(dim=0) / scale.square()
    return per_strain.mean(), per_strain


def _assemble_forward(
    beta_net: nn.Module,
    environment: torch.Tensor,
    initial_state_logits: torch.Tensor,
    internal_state_logits: torch.Tensor,
    config: MultipleShootingReconstructionConfig,
) -> dict[str, Any]:
    initial_state = bounded_segment_states(initial_state_logits.unsqueeze(0), config.state_floor).squeeze(0)
    raw_betas, attention = beta_net(environment)
    if raw_betas.shape != (environment.shape[0], 3):
        raise MultipleShootingReconstructionError("beta network must return shape (T,3)")
    if config.beta_output_contract == BETA_OUTPUT_CONTRACT_RAW_LOGIT:
        if getattr(beta_net, "beta_output_semantics", None) != BETA_OUTPUT_CONTRACT_RAW_LOGIT:
            raise MultipleShootingReconstructionError(
                "raw-logit beta_output_contract requires a beta network declaring raw_beta_logits_softplus_v2"
            )
        # Exactly one positivity transform: raw beta logits -> physical daily beta.
        betas = F.softplus(raw_betas) + torch.finfo(raw_betas.dtype).eps
    elif config.beta_output_contract == BETA_OUTPUT_CONTRACT_LEGACY:
        # Backward-compatible path for frozen legacy models that already emit
        # beta-scale values.  The low-temperature smooth lower bound is nearly
        # identity for positive beta and does not silently apply a second normal
        # softplus transform.
        beta_temperature = torch.as_tensor(
            config.beta_positive_temperature, dtype=raw_betas.dtype, device=raw_betas.device
        )
        betas = beta_temperature * F.softplus(raw_betas / beta_temperature) + torch.finfo(raw_betas.dtype).eps
    else:  # defensive after config validation, for direct private calls.
        raise MultipleShootingReconstructionError("unrecognized beta_output_contract")
    spec = MultipleShootingSpec(
        segment_weeks=config.segment_weeks,
        continuity_weight=config.continuity_weight,
        state_floor=config.state_floor,
        anchor_strategy="latent_state_only",
        development_realization="hong_kong_observed_trajectory_reconstruction_v1",
    )
    segmented = integrate_multiple_shooting(
        betas, initial_state, internal_state_logits, config.gamma, config.omega, spec,
        competition_kappa=config.competition_kappa,
    )
    states = torch.cat(segmented["segment_states"], dim=0)
    incidence = predict_incidence(
        states, config.rho, config.gamma,
        observation_operator=config.observation_operator,
        days_per_week=7.0,
    )
    return {
        "initial_state": initial_state,
        "betas": betas,
        "attention": attention,
        "states": states,
        "incidence": incidence,
        **segmented,
    }


def _require_unchanged_physics_gate(physics: Mapping[str, Any], *, scope: str) -> dict[str, Any]:
    """Fail closed unless a trajectory satisfies the frozen hard-RK4 gates."""
    values = {
        "max_mass_error": float(physics["max_mass_error"] if "max_mass_error" in physics else physics["max_mass_error_from_one"]),
        "minimum_state": float(physics["min_state"]),
        "max_one_week_defect": float(physics["max_one_week_defect"]),
    }
    passed = (
        values["max_mass_error"] <= FORMAL_PHYSICS_GATES["max_mass_error"]
        and values["minimum_state"] >= FORMAL_PHYSICS_GATES["minimum_state"]
        and values["max_one_week_defect"] <= FORMAL_PHYSICS_GATES["max_one_week_defect"]
    )
    decision = {
        "scope": scope,
        "policy": "unchanged_hard_rk4_physics_gate",
        "thresholds": dict(FORMAL_PHYSICS_GATES),
        "observed": values,
        "passed": bool(passed),
    }
    if not passed:
        raise MultipleShootingReconstructionError(
            f"{scope} violated the unchanged hard-RK4 physics gate: {decision}"
        )
    return decision


def _physics_metrics(
    *, segment_states: Sequence[torch.Tensor], terminals: torch.Tensor,
    betas: torch.Tensor, boundaries: Sequence[tuple[int, int]],
    initial_states: torch.Tensor, gamma: float, omega: float, competition_kappa: float = 0.0,
) -> dict[str, float]:
    """Audit each hard-RK4 segment without pretending boundaries are continuous."""
    if len(segment_states) != len(terminals) or len(segment_states) != len(boundaries):
        raise RuntimeError("segment physics inputs have inconsistent segment counts")
    trajectory = torch.cat(tuple(segment_states) + (terminals[-1:].reshape(1, 9),), dim=0)
    masses = trajectory[:, 0:3] + trajectory[:, 3:6] + trajectory[:, 6:9]
    # States are assembled across segment starts; audit mass one instead of
    # comparing every row to segment zero, because each segment has its own mass-conserving start.
    mass_error = torch.max(torch.abs(masses - 1.0))
    defects = []
    for segment, terminal, (start, end) in zip(segment_states, terminals, boundaries):
        step_predictions = torch.stack([
            rk4_week_step(
                segment[row], betas[start + row], gamma, omega,
                competition_kappa=competition_kappa,
            )
            for row in range(end - start)
        ])
        recorded_next = torch.cat((segment[1:], terminal.unsqueeze(0)), dim=0)
        defects.append(torch.max(torch.abs(step_predictions - recorded_next)))
    return {
        "min_state": float(trajectory.min().detach().cpu()),
        "max_state": float(trajectory.max().detach().cpu()),
        "max_mass_error_from_one": float(mass_error.detach().cpu()),
        "max_one_week_defect": float(torch.stack(defects).max().detach().cpu()),
        "min_beta": float(betas.min().detach().cpu()),
        "max_beta": float(betas.max().detach().cpu()),
        "segment_count": float(initial_states.shape[0]),
    }


def _single_shooting_audit(
    *, betas: torch.Tensor, initial_state: torch.Tensor,
    target: torch.Tensor, scale: torch.Tensor, config: MultipleShootingReconstructionConfig,
    auxiliary_contract: Mapping[str, Any],
) -> dict[str, Any]:
    # Preserve the existing fail-closed auxiliary requirement.  The result is a
    # diagnostic of global closure, not the checkpoint-selection objective.
    require_formal_single_shooting(
        dict(auxiliary_contract),
        evaluation_mode="full_single_shooting_from_initial_state",
        physics_policy_unchanged=True,
    )
    states, terminal = integrate_sirs(
        betas, initial_state, config.gamma, config.omega,
        competition_kappa=config.competition_kappa,
    )
    incidence = predict_incidence(
        states, config.rho, config.gamma,
        observation_operator=config.observation_operator,
        days_per_week=7.0,
    )
    loss, per_strain = _incidence_loss(incidence, target, scale)
    trajectory = torch.cat((states, terminal.unsqueeze(0)), dim=0)
    mass = trajectory[:, 0:3] + trajectory[:, 3:6] + trajectory[:, 6:9]
    integrated_next = torch.stack([
        rk4_week_step(
            states[week], betas[week], config.gamma, config.omega,
            competition_kappa=config.competition_kappa,
        )
        for week in range(betas.shape[0])
    ])
    recorded_next = torch.cat((states[1:], terminal.unsqueeze(0)), dim=0)
    return {
        "evaluation_mode": "full_single_shooting_from_initial_state",
        "incidence": incidence.detach().cpu(),
        "states": states.detach().cpu(),
        "terminal_state": terminal.detach().cpu(),
        "loss": float(loss.detach().cpu()),
        "per_strain_loss": per_strain.detach().cpu().tolist(),
        "physics": {
            "min_state": float(trajectory.min().detach().cpu()),
            "max_state": float(trajectory.max().detach().cpu()),
            "max_mass_error": float(torch.max(torch.abs(mass - 1.0)).detach().cpu()),
            "max_one_week_defect": float(torch.max(torch.abs(integrated_next - recorded_next)).detach().cpu()),
            "min_beta": float(betas.min().detach().cpu()),
            "max_beta": float(betas.max().detach().cpu()),
        },
        "contract_checked": True,
        "interpretation": "global-closure diagnostic only; not the multiple-shooting reconstruction objective",
    }


def train_multiple_shooting_reconstruction(
    environment: Any,
    incidence: Any,
    initial_state_guess: Any,
    *,
    beta_net: nn.Module,
    config: MultipleShootingReconstructionConfig | None = None,
    device: str | torch.device = "cpu",
    verbose: bool = False,
    epoch_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> MultipleShootingReconstructionResult:
    """Fit one contiguous observed trajectory with latent state-only shooting starts.

    No holdout outcomes, future labels, or incidence-derived boundary anchors are
    accepted by this function.  It deliberately takes one complete observed
    trajectory, making its output an in-sample reconstruction.
    """
    if not isinstance(beta_net, nn.Module):
        raise TypeError("beta_net must be a torch.nn.Module")
    cfg = (config or MultipleShootingReconstructionConfig()).validate()
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise MultipleShootingReconstructionError("CUDA was requested but is unavailable")
    dtype = torch.float64
    env = _validate_tensor("environment", environment, ndim=3, shape_tail=(int(torch.as_tensor(environment).shape[-1]),))
    target = _validate_tensor("incidence", incidence, ndim=2, shape_tail=(3,))
    if env.shape[0] != target.shape[0]:
        raise MultipleShootingReconstructionError("environment and incidence must have the same number of weeks")
    if bool((target < 0).any()):
        raise MultipleShootingReconstructionError("incidence must be non-negative")
    env = env.to(device=requested, dtype=dtype)
    target = target.to(device=requested, dtype=dtype)
    initial_guess = torch.as_tensor(initial_state_guess, dtype=dtype, device=requested)
    initial_logits = _state_logits_from_state(initial_guess, cfg.state_floor).detach().clone()
    if cfg.optimize_initial_state:
        initial_logits = nn.Parameter(initial_logits)
    spec = MultipleShootingSpec(
        segment_weeks=cfg.segment_weeks,
        continuity_weight=cfg.continuity_weight,
        state_floor=cfg.state_floor,
        anchor_strategy="latent_state_only",
        development_realization="hong_kong_observed_trajectory_reconstruction_v1",
    )
    n_internal = len(spec.contract()["spec"])  # validate contract before parameter construction
    del n_internal
    n_segments = math.ceil(env.shape[0] / cfg.segment_weeks)
    internal_logits = nn.Parameter(_initialize_internal_state_logits(initial_logits, n_segments))
    beta_net = beta_net.to(device=requested, dtype=dtype)
    _seed_everything(cfg.optimization_seed, cfg.deterministic_algorithms)
    # Initialise after the seed is set only when callers supply a freshly made net;
    # existing beta-net weights are intentionally treated as an explicit input.
    parameters = list(beta_net.parameters()) + [internal_logits]
    if cfg.optimize_initial_state:
        parameters.append(initial_logits)
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scale = _safe_variance_scale(target, cfg.variance_floor_fraction)
    best_metric = math.inf
    best_snapshot: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    stale = 0

    for epoch in range(cfg.epochs):
        beta_net.train()
        optimizer.zero_grad(set_to_none=True)
        forward = _assemble_forward(beta_net, env, initial_logits, internal_logits, cfg)
        data_loss, per_strain = _incidence_loss(forward["incidence"], target, scale)
        smoothness = (
            (forward["betas"][1:] - forward["betas"][:-1]).square().mean()
            if forward["betas"].shape[0] > 1 else forward["betas"].new_zeros(())
        )
        states = forward["states"]
        state_bounds = (F.relu(-states).square() + F.relu(states - 1.0).square()).mean()
        total = (
            data_loss + forward["continuity_loss"]
            + cfg.beta_smoothness_weight * smoothness
            + cfg.state_bounds_weight * state_bounds
        )
        if not bool(torch.isfinite(total)):
            raise FloatingPointError(f"non-finite reconstruction loss at epoch {epoch}")
        total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip_norm).detach().cpu())
        optimizer.step()

        beta_net.eval()
        with torch.no_grad():
            evaluated = _assemble_forward(beta_net, env, initial_logits, internal_logits, cfg)
            metric, evaluated_per_strain = _incidence_loss(evaluated["incidence"], target, scale)
            metric_value = float(metric.detach().cpu())
            row = {
                "epoch": float(epoch + 1),
                "loss_total_preupdate": float(total.detach().cpu()),
                "loss_reconstruction": metric_value,
                "loss_h1": float(evaluated_per_strain[0].detach().cpu()),
                "loss_h3": float(evaluated_per_strain[1].detach().cpu()),
                "loss_b": float(evaluated_per_strain[2].detach().cpu()),
                "loss_continuity_weighted": float(evaluated["continuity_loss"].detach().cpu()),
                "loss_continuity_unweighted": float(evaluated["unweighted_continuity_loss"].detach().cpu()),
                "loss_beta_smoothness": float(smoothness.detach().cpu()),
                "loss_state_bounds": float(state_bounds.detach().cpu()),
                "gradient_norm": grad_norm,
            }
            history.append(row)
            is_new_best = metric_value < best_metric - cfg.min_delta
            if is_new_best:
                best_metric = metric_value
                best_snapshot = {
                    "beta_net": deepcopy(beta_net.state_dict()),
                    "initial_logits": initial_logits.detach().cpu().clone(),
                    "internal_logits": internal_logits.detach().cpu().clone(),
                    "epoch": epoch + 1,
                }
                stale = 0
            else:
                stale += 1
            if epoch_callback is not None:
                payload: dict[str, Any] = {
                    "epoch": int(epoch + 1),
                    "history": dict(row),
                    "is_new_best": bool(is_new_best),
                    "best_epoch": int(best_snapshot["epoch"]),
                    "best_metric": float(best_metric),
                }
                if is_new_best:
                    payload["checkpoint"] = {
                        "beta_net": deepcopy(best_snapshot["beta_net"]),
                        "initial_logits": best_snapshot["initial_logits"].clone(),
                        "internal_logits": best_snapshot["internal_logits"].clone(),
                    }
                epoch_callback(payload)
        if verbose and (epoch == 0 or epoch + 1 == cfg.epochs or (epoch + 1) % 100 == 0):
            print(
                f"reconstruction epoch={epoch + 1}/{cfg.epochs} loss={row['loss_reconstruction']:.6g} "
                f"continuity={row['loss_continuity_weighted']:.6g} grad={grad_norm:.4g}"
            )
        if cfg.patience is not None and stale >= cfg.patience:
            break

    if best_snapshot is None:
        raise RuntimeError("reconstruction did not create a checkpoint")
    beta_net.load_state_dict(best_snapshot["beta_net"], strict=True)
    with torch.no_grad():
        initial_logits.copy_(best_snapshot["initial_logits"].to(device=requested, dtype=dtype))
        internal_logits.copy_(best_snapshot["internal_logits"].to(device=requested, dtype=dtype))
        beta_net.eval()
        final = _assemble_forward(beta_net, env, initial_logits, internal_logits, cfg)
        physics = _physics_metrics(
            segment_states=final["segment_states"], terminals=final["segment_terminals"],
            betas=final["betas"], boundaries=final["boundaries"],
            initial_states=final["segment_initial_states"], gamma=cfg.gamma, omega=cfg.omega,
            competition_kappa=cfg.competition_kappa,
        )
        single = _single_shooting_audit(
            betas=final["betas"], initial_state=final["initial_state"], target=target, scale=scale,
            config=cfg, auxiliary_contract=final["contract"],
        )
        reconstruction_gate = _require_unchanged_physics_gate(
            physics, scope="segmented_multiple_shooting_reconstruction"
        )
        single["physics_gate"] = _require_unchanged_physics_gate(
            single["physics"], scope="full_single_shooting_diagnostic"
        )

    return MultipleShootingReconstructionResult(
        model=beta_net,
        initial_state=final["initial_state"].detach().cpu().clone(),
        initial_state_logits=initial_logits.detach().cpu().clone(),
        internal_state_logits=nn.Parameter(internal_logits.detach().cpu().clone(), requires_grad=False),
        states=final["states"].detach().cpu().clone(),
        terminal_states=final["segment_terminals"].detach().cpu().clone(),
        incidence=final["incidence"].detach().cpu().clone(),
        betas=final["betas"].detach().cpu().clone(),
        attention=final["attention"].detach().cpu(),
        continuity_loss=final["continuity_loss"].detach().cpu().clone(),
        unweighted_continuity_loss=final["unweighted_continuity_loss"].detach().cpu().clone(),
        per_boundary_continuity_loss=final["per_boundary_continuity_loss"].detach().cpu().clone(),
        history=history,
        best_epoch=int(best_snapshot["epoch"]),
        last_epoch=int(history[-1]["epoch"]),
        best_metric=float(best_metric),
        reconstruction_physics=physics,
        single_shooting=single,
        contract={
            "schema": SCHEMA_VERSION,
            "estimand": "in_sample_ode_constrained_reconstruction",
            "forecast_claim_authorized": False,
            "future_incidence_boundary_anchor_allowed": False,
            "cross_policy_gap_trajectory_bridge_allowed": False,
            "rho": float(cfg.rho),
            "dynamics_variant": cfg.dynamics_variant,
            "competition_kappa_per_day": float(cfg.competition_kappa),
            "beta_output_contract": cfg.beta_output_contract,
            "beta_network_output_semantics": getattr(beta_net, "beta_output_semantics", None),
            "config": asdict(cfg),
            "segmented_reconstruction_physics_gate": reconstruction_gate,
            "multiple_shooting_auxiliary_contract": final["contract"],
            "single_shooting_audit_required": True,
        },
    )


__all__ = [
    "SCHEMA_VERSION", "FORMAL_PHYSICS_GATES", "BETA_OUTPUT_CONTRACT_LEGACY",
    "BETA_OUTPUT_CONTRACT_RAW_LOGIT", "MultipleShootingReconstructionConfig",
    "MultipleShootingReconstructionError", "MultipleShootingReconstructionResult",
    "train_multiple_shooting_reconstruction",
]
