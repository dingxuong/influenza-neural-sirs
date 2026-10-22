"""Differentiable SIRS dynamics with a weekly transmission rate.

State order: [S_H1, S_H3, S_B, I_H1, I_H3, I_B, R_H1, R_H3, R_B].
The RK4 integrator applies no state clipping or renormalization, so its
forward map and gradients follow the stated discretization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from SIRS_PINN_v2.models.networks import AttentionBetaNet

ObservationOperator = Literal["point_prevalence", "weekly_cumulative_infection_flow"]
TensorOrFloat = Union[torch.Tensor, float]

_POINT_PREVALENCE = "point_prevalence"
_WEEKLY_CUMULATIVE_FLOW = "weekly_cumulative_infection_flow"
_VALID_OBSERVATION_OPERATORS = {_POINT_PREVALENCE, _WEEKLY_CUMULATIVE_FLOW}


def _require_floating_tensor(name: str, value: torch.Tensor, last_dim: int) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype, got {value.dtype}")
    if value.ndim < 1 or value.shape[-1] != last_dim:
        raise ValueError(
            f"{name} must have final dimension {last_dim}, got shape {tuple(value.shape)}"
        )


def _as_scalar_like(name: str, value: TensorOrFloat, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        if value.device != reference.device:
            raise ValueError(
                f"{name} is on {value.device}, but the state/input is on {reference.device}"
            )
        return value.to(dtype=reference.dtype)
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a scalar float or tensor, got {type(value).__name__}")
    return reference.new_tensor(float(value))


def _validate_nonnegative_scalar(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    if bool((value < 0).any()):
        raise ValueError(f"{name} must be non-negative")


def _validate_positive_scalar(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    if bool((value <= 0).any()):
        raise ValueError(f"{name} must be strictly positive")


def _validate_state_beta_pair(state: torch.Tensor, beta: torch.Tensor) -> None:
    _require_floating_tensor("state", state, 9)
    _require_floating_tensor("beta", beta, 3)
    if state.device != beta.device:
        raise ValueError(f"state and beta must share a device, got {state.device} and {beta.device}")
    if state.dtype != beta.dtype:
        raise ValueError(f"state and beta must share a dtype, got {state.dtype} and {beta.dtype}")
    try:
        torch.broadcast_shapes(state.shape[:-1], beta.shape[:-1])
    except RuntimeError as exc:
        raise ValueError(
            "state and beta leading dimensions must be broadcast-compatible, "
            f"got {tuple(state.shape)} and {tuple(beta.shape)}"
        ) from exc


def sirs_rhs(
    state: torch.Tensor,
    beta: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    competition_kappa: TensorOrFloat = 0.0,
) -> torch.Tensor:
    """Return the continuous-time SIRS right-hand side in project state order.

    ``state`` has final dimension 9 and ``beta`` final dimension 3. Leading
    dimensions may be broadcast-compatible. Rates are per day.
    """
    _validate_state_beta_pair(state, beta)
    gamma_t = _as_scalar_like("gamma", gamma, state)
    omega_t = _as_scalar_like("omega", omega, state)
    kappa_t = _as_scalar_like("competition_kappa", competition_kappa, state)
    _validate_nonnegative_scalar("gamma", gamma_t)
    _validate_nonnegative_scalar("omega", omega_t)
    _validate_nonnegative_scalar("competition_kappa", kappa_t)

    susceptible = state[..., 0:3]
    infectious = state[..., 3:6]
    recovered = state[..., 6:9]
    infection = beta * susceptible * infectious
    # A deliberately low-dimensional M2 comparator: a shared non-negative
    # heterologous competition/cross-protection rate transfers susceptible mass
    # directly to the recovered compartment.  It preserves S+I+R=1 separately
    # for H1, H3 and B, and exactly reduces to the independent M1 RHS at kappa=0.
    heterologous_pressure = kappa_t * susceptible * (
        infectious.sum(dim=-1, keepdim=True) - infectious
    )
    return torch.cat(
        (
            -infection + omega_t * recovered - heterologous_pressure,
            infection - gamma_t * infectious,
            gamma_t * infectious - omega_t * recovered + heterologous_pressure,
        ),
        dim=-1,
    )


@overload
def rk4_week_step(
    state: torch.Tensor,
    beta: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_infection_flow: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def rk4_week_step(
    state: torch.Tensor,
    beta: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_infection_flow: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def rk4_week_step(
    state: torch.Tensor,
    beta: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_infection_flow: bool = False,
    competition_kappa: TensorOrFloat = 0.0,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Advance one piecewise-constant-beta week with differentiable RK4.

    ``state`` and ``beta`` may carry broadcast-compatible leading batch
    dimensions; every batch member still receives exactly the declared RK4
    calculation and the default seven one-day substeps.

    The default ``7`` one-day steps is numerically equivalent to the existing
    integrator in :mod:`SIRS_PINN_v2.analysis.hard_ode_synthetic`.  If requested,
    the second return value is the RK4-consistent integral of ``beta * S * I``
    over the week (new-infection flow for each strain).
    """
    _validate_state_beta_pair(state, beta)
    leading_shape = torch.broadcast_shapes(state.shape[:-1], beta.shape[:-1])
    state = torch.broadcast_to(state, leading_shape + (9,))
    beta = torch.broadcast_to(beta, leading_shape + (3,))
    if not isinstance(days_per_week, int) or isinstance(days_per_week, bool) or days_per_week <= 0:
        raise ValueError(f"days_per_week must be a positive integer, got {days_per_week!r}")
    if not isinstance(step_size_days, (int, float)) or isinstance(step_size_days, bool):
        raise TypeError("step_size_days must be a positive number")
    if not (float(step_size_days) > 0.0):
        raise ValueError(f"step_size_days must be positive, got {step_size_days!r}")

    gamma_t = _as_scalar_like("gamma", gamma, state)
    omega_t = _as_scalar_like("omega", omega, state)
    kappa_t = _as_scalar_like("competition_kappa", competition_kappa, state)
    _validate_nonnegative_scalar("gamma", gamma_t)
    _validate_nonnegative_scalar("omega", omega_t)
    _validate_nonnegative_scalar("competition_kappa", kappa_t)
    step = state.new_tensor(float(step_size_days))

    current = state
    cumulative_flow = torch.zeros_like(beta)
    for _ in range(days_per_week):
        start = current
        k1 = sirs_rhs(start, beta, gamma_t, omega_t, competition_kappa=kappa_t)
        stage2 = start + 0.5 * step * k1
        k2 = sirs_rhs(stage2, beta, gamma_t, omega_t, competition_kappa=kappa_t)
        stage3 = start + 0.5 * step * k2
        k3 = sirs_rhs(stage3, beta, gamma_t, omega_t, competition_kappa=kappa_t)
        stage4 = start + step * k3
        k4 = sirs_rhs(stage4, beta, gamma_t, omega_t, competition_kappa=kappa_t)

        current = start + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

        if return_infection_flow:
            flow1 = beta * start[..., 0:3] * start[..., 3:6]
            flow2 = beta * stage2[..., 0:3] * stage2[..., 3:6]
            flow3 = beta * stage3[..., 0:3] * stage3[..., 3:6]
            flow4 = beta * stage4[..., 0:3] * stage4[..., 3:6]
            cumulative_flow = cumulative_flow + step * (flow1 + 2.0 * flow2 + 2.0 * flow3 + flow4) / 6.0

    if return_infection_flow:
        return current, cumulative_flow
    return current


@overload
def integrate_sirs(
    beta_week: torch.Tensor,
    initial_state: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_weekly_infection_flow: Literal[False] = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def integrate_sirs(
    beta_week: torch.Tensor,
    initial_state: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_weekly_infection_flow: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def integrate_sirs(
    beta_week: torch.Tensor,
    initial_state: torch.Tensor,
    gamma: TensorOrFloat,
    omega: TensorOrFloat,
    *,
    days_per_week: int = 7,
    step_size_days: float = 1.0,
    return_weekly_infection_flow: bool = False,
    competition_kappa: TensorOrFloat = 0.0,
) -> Union[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Integrate weekly beta and return weekly-start states plus terminal state.

    Parameters
    ----------
    beta_week:
        Tensor of shape ``(n_weeks, 3)``. Beta is constant within each week.
    initial_state:
        Tensor of shape ``(9,)`` in the project state order.

    Returns
    -------
    states, terminal_state
        ``states`` has shape ``(n_weeks, 9)`` and contains the state at the
        *start* of each week. ``terminal_state`` is the state after all weeks.
    states, terminal_state, weekly_infection_flow
        When ``return_weekly_infection_flow=True``; flow has shape
        ``(n_weeks, 3)`` and is the integrated new-infection flow per week.
    """
    _require_floating_tensor("beta_week", beta_week, 3)
    _require_floating_tensor("initial_state", initial_state, 9)
    if beta_week.ndim != 2:
        raise ValueError(f"beta_week must have shape (n_weeks, 3), got {tuple(beta_week.shape)}")
    if initial_state.ndim != 1:
        raise ValueError(f"initial_state must have shape (9,), got {tuple(initial_state.shape)}")
    if beta_week.device != initial_state.device:
        raise ValueError(
            f"beta_week and initial_state must share a device, got {beta_week.device} and {initial_state.device}"
        )
    if beta_week.dtype != initial_state.dtype:
        raise ValueError(
            f"beta_week and initial_state must share a dtype, got {beta_week.dtype} and {initial_state.dtype}"
        )

    state = initial_state
    states = []
    flows = []
    for week in range(beta_week.shape[0]):
        states.append(state)
        if return_weekly_infection_flow:
            state, flow = rk4_week_step(
                state,
                beta_week[week],
                gamma,
                omega,
                days_per_week=days_per_week,
                step_size_days=step_size_days,
                return_infection_flow=True,
                competition_kappa=competition_kappa,
            )
            flows.append(flow)
        else:
            state = rk4_week_step(
                state,
                beta_week[week],
                gamma,
                omega,
                days_per_week=days_per_week,
                step_size_days=step_size_days,
                competition_kappa=competition_kappa,
            )

    # Empty inputs remain well-defined and preserve dtype/device.
    stacked_states = torch.stack(states, dim=0) if states else initial_state.new_empty((0, 9))
    if return_weekly_infection_flow:
        stacked_flows = torch.stack(flows, dim=0) if flows else beta_week.new_empty((0, 3))
        return stacked_states, state, stacked_flows
    return stacked_states, state


def predict_incidence(
    states: torch.Tensor,
    rho: TensorOrFloat,
    gamma: TensorOrFloat,
    *,
    observation_operator: ObservationOperator = _POINT_PREVALENCE,
    days_per_week: float = 7.0,
    weekly_infection_flow: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map latent SIRS trajectories to observed weekly incidence.

    ``point_prevalence`` reproduces the project's existing operator
    ``rho * gamma * I_week_start * days_per_week``.

    ``weekly_cumulative_infection_flow`` uses ``rho`` times the RK4-integrated
    weekly new-infection flow.  The caller must provide that flow explicitly;
    the two observation assumptions are never selected implicitly.
    """
    _require_floating_tensor("states", states, 9)
    if states.ndim != 2:
        raise ValueError(f"states must have shape (n_weeks, 9), got {tuple(states.shape)}")
    if observation_operator not in _VALID_OBSERVATION_OPERATORS:
        raise ValueError(
            f"unknown observation_operator {observation_operator!r}; expected one of "
            f"{sorted(_VALID_OBSERVATION_OPERATORS)}"
        )

    rho_t = _as_scalar_like("rho", rho, states)
    _validate_positive_scalar("rho", rho_t)

    if observation_operator == _POINT_PREVALENCE:
        gamma_t = _as_scalar_like("gamma", gamma, states)
        _validate_nonnegative_scalar("gamma", gamma_t)
        if not isinstance(days_per_week, (int, float)) or isinstance(days_per_week, bool):
            raise TypeError("days_per_week must be a positive number")
        if not float(days_per_week) > 0.0:
            raise ValueError(f"days_per_week must be positive, got {days_per_week!r}")
        return states[:, 3:6] * rho_t * gamma_t * float(days_per_week)

    if weekly_infection_flow is None:
        raise ValueError(
            "weekly_infection_flow is required for weekly_cumulative_infection_flow"
        )
    _require_floating_tensor("weekly_infection_flow", weekly_infection_flow, 3)
    if weekly_infection_flow.ndim != 2 or weekly_infection_flow.shape[0] != states.shape[0]:
        raise ValueError(
            "weekly_infection_flow must have shape (n_weeks, 3) matching states; "
            f"got {tuple(weekly_infection_flow.shape)} for states {tuple(states.shape)}"
        )
    if weekly_infection_flow.device != states.device or weekly_infection_flow.dtype != states.dtype:
        raise ValueError("weekly_infection_flow must share states' device and dtype")
    return rho_t * weekly_infection_flow


class _StrictlyPositive(nn.Module):
    """Softplus parametrization with a small positive floor and right inverse."""

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be strictly positive")
        self.epsilon = float(epsilon)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return F.softplus(raw) + self.epsilon

    def right_inverse(self, constrained: torch.Tensor) -> torch.Tensor:
        shifted = torch.clamp(constrained - self.epsilon, min=torch.finfo(constrained.dtype).tiny)
        # Stable inverse softplus: x + log(-expm1(-x)).
        return shifted + torch.log(-torch.expm1(-shifted))


def make_beta0_strictly_positive(
    beta_net: AttentionBetaNet,
    *,
    epsilon: float = 1e-8,
) -> AttentionBetaNet:
    """Parametrize an ``AttentionBetaNet.beta_0`` as softplus(raw) + epsilon.

    The operation is in-place and preserves the currently visible positive
    initialization through the parametrization's right inverse.
    """
    if not isinstance(beta_net, AttentionBetaNet):
        raise TypeError(
            "beta_net must be an AttentionBetaNet so its beta_0 contract is known, "
            f"got {type(beta_net).__name__}"
        )
    if not hasattr(beta_net, "beta_0"):
        raise ValueError("beta_net has no beta_0 parameter")
    if parametrize.is_parametrized(beta_net, "beta_0"):
        return beta_net
    if bool((beta_net.beta_0.detach() <= 0).any()):
        raise ValueError("existing beta_0 values must be positive before parametrization")
    parametrize.register_parametrization(beta_net, "beta_0", _StrictlyPositive(epsilon))
    return beta_net


@dataclass(frozen=True)
class HardRK4Output:
    """Structured output of :class:`HardRK4SIRSModel`."""

    betas: torch.Tensor
    attention: torch.Tensor
    states: torch.Tensor
    terminal_state: torch.Tensor
    incidence: torch.Tensor
    weekly_infection_flow: Optional[torch.Tensor]


class HardRK4SIRSModel(nn.Module):
    """Attention-driven beta with states generated exclusively by hard RK4.

    The model contains no independent state network.  ``beta_0`` is strictly
    positive by construction through a softplus parametrization of the existing
    :class:`AttentionBetaNet` parameter.
    """

    def __init__(
        self,
        input_dim: int,
        *,
        gamma: float,
        omega: float,
        rho: float,
        hidden_dim: int = 64,
        seq_len: int = 4,
        num_heads: int = 1,
        attention_dropout: float = 0.0,
        days_per_week: int = 7,
        step_size_days: float = 1.0,
        observation_operator: ObservationOperator = _POINT_PREVALENCE,
        beta0_epsilon: float = 1e-8,
        beta_net: Optional[AttentionBetaNet] = None,
    ) -> None:
        super().__init__()
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}")
        if observation_operator not in _VALID_OBSERVATION_OPERATORS:
            raise ValueError(
                f"unknown observation_operator {observation_operator!r}; expected one of "
                f"{sorted(_VALID_OBSERVATION_OPERATORS)}"
            )
        if not isinstance(days_per_week, int) or isinstance(days_per_week, bool) or days_per_week <= 0:
            raise ValueError("days_per_week must be a positive integer")
        if not float(step_size_days) > 0.0:
            raise ValueError("step_size_days must be positive")
        if gamma < 0 or omega < 0 or rho <= 0:
            raise ValueError("gamma and omega must be non-negative, and rho must be positive")

        if beta_net is None:
            beta_net = AttentionBetaNet(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                seq_len=seq_len,
                num_heads=num_heads,
                attention_dropout=attention_dropout,
            )
        self.beta_net = make_beta0_strictly_positive(beta_net, epsilon=beta0_epsilon)
        self.register_buffer("gamma", torch.tensor(float(gamma)))
        self.register_buffer("omega", torch.tensor(float(omega)))
        self.register_buffer("rho", torch.tensor(float(rho)))
        self.days_per_week = days_per_week
        self.step_size_days = float(step_size_days)
        self.observation_operator = observation_operator
        self.input_dim = input_dim
        self.seq_len = seq_len

    def forward(self, env_seq: torch.Tensor, initial_state: torch.Tensor) -> HardRK4Output:
        _require_floating_tensor("env_seq", env_seq, self.input_dim)
        if env_seq.ndim != 3:
            raise ValueError(
                f"env_seq must have shape (n_weeks, seq_len, input_dim), got {tuple(env_seq.shape)}"
            )
        if env_seq.shape[1] != self.seq_len:
            raise ValueError(
                f"env_seq sequence length must be {self.seq_len}, got {env_seq.shape[1]}"
            )
        _require_floating_tensor("initial_state", initial_state, 9)
        if initial_state.ndim != 1:
            raise ValueError(f"initial_state must have shape (9,), got {tuple(initial_state.shape)}")
        if env_seq.device != initial_state.device or env_seq.dtype != initial_state.dtype:
            raise ValueError("env_seq and initial_state must share device and dtype")

        betas, attention = self.beta_net(env_seq)
        if betas.shape != (env_seq.shape[0], 3):
            raise RuntimeError(
                "beta_net violated its output contract: expected beta shape "
                f"{(env_seq.shape[0], 3)}, got {tuple(betas.shape)}"
            )
        if bool((betas <= 0).any()):
            raise RuntimeError("beta_net produced a non-positive beta despite positive beta_0")

        need_flow = self.observation_operator == _WEEKLY_CUMULATIVE_FLOW
        if need_flow:
            states, terminal_state, weekly_flow = integrate_sirs(
                betas,
                initial_state,
                self.gamma,
                self.omega,
                days_per_week=self.days_per_week,
                step_size_days=self.step_size_days,
                return_weekly_infection_flow=True,
            )
        else:
            states, terminal_state = integrate_sirs(
                betas,
                initial_state,
                self.gamma,
                self.omega,
                days_per_week=self.days_per_week,
                step_size_days=self.step_size_days,
            )
            weekly_flow = None

        incidence = predict_incidence(
            states,
            self.rho,
            self.gamma,
            observation_operator=self.observation_operator,
            days_per_week=self.days_per_week * self.step_size_days,
            weekly_infection_flow=weekly_flow,
        )
        return HardRK4Output(
            betas=betas,
            attention=attention,
            states=states,
            terminal_state=terminal_state,
            incidence=incidence,
            weekly_infection_flow=weekly_flow,
        )


__all__ = [
    "HardRK4Output",
    "HardRK4SIRSModel",
    "ObservationOperator",
    "integrate_sirs",
    "make_beta0_strictly_positive",
    "predict_incidence",
    "rk4_week_step",
    "sirs_rhs",
]
