"""Generic beta-network adapter for differentiable hard-RK4 SIRS dynamics.

This module is deliberately independent of the existing hard-RK4 model wrapper.
It accepts any :class:`torch.nn.Module` whose ``forward`` method returns the
project-wide ``(betas, attention)`` pair.  In particular, the adapter does not
inspect a beta-network class, assume a ``beta_0`` attribute, or add another beta
parameterization.

The observation cadence remains weekly.  Each weekly, piecewise-constant beta
is integrated by the existing hard-RK4 solver using seven one-day substeps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Dict, Union

import torch
import torch.nn as nn

from SIRS_PINN_v2.models.hard_rk4 import (
    ObservationOperator,
    integrate_sirs,
    predict_incidence,
)

AttentionOutput = Union[torch.Tensor, Dict[str, Any]]

_POINT_PREVALENCE = "point_prevalence"
_WEEKLY_CUMULATIVE_FLOW = "weekly_cumulative_infection_flow"
_VALID_OBSERVATION_OPERATORS = {
    _POINT_PREVALENCE,
    _WEEKLY_CUMULATIVE_FLOW,
}
_NUM_LAG_WEEKS = 4
_DAYS_PER_WEEK = 7
_STEP_SIZE_DAYS = 1.0


def _validate_rate(name: str, value: Real, *, strictly_positive: bool) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar, got {type(value).__name__}")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and converted <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    if not strictly_positive and converted < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return converted


def _require_floating_tensor(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype, got {value.dtype}")


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


@dataclass(frozen=True)
class GenericHardRK4Output:
    """Outputs from :class:`GenericHardRK4BetaAdapter`.

    ``states`` contains the state at the start of each observation week;
    ``terminal`` is the state after the final week. ``weekly_flow`` is always
    returned, including under the point-prevalence observation operator, so A/B/C
    model comparisons can audit the same latent RK4 flow without rerunning the
    dynamics. ``attention`` is the exact object returned by ``beta_net``.
    """

    betas: torch.Tensor
    states: torch.Tensor
    terminal: torch.Tensor
    incidence: torch.Tensor
    weekly_flow: torch.Tensor
    attention: AttentionOutput


class GenericHardRK4BetaAdapter(nn.Module):
    """Drive existing hard-RK4 SIRS dynamics with an arbitrary beta network.

    Parameters
    ----------
    beta_net:
        Any ``nn.Module`` implementing ``forward(environment) -> (betas,
        attention)``. ``betas`` must have shape ``(T, 3)`` and be finite,
        floating, and strictly positive. Attention may be a tensor or a dict and
        is returned without transformation.
    gamma, omega:
        Non-negative per-day recovery and waning rates.
    rho:
        Strictly positive observation multiplier.
    observation_operator:
        Either ``"point_prevalence"`` or
        ``"weekly_cumulative_infection_flow"``.

    Notes
    -----
    Accepted environmental layouts are the weekly rich-summary representation
    ``(T, 4, F)`` and the hierarchical daily representation ``(T, 4, 7, 7)``.
    The adapter intentionally does not hard-code any beta-network type and does
    not parameterize or otherwise modify beta baselines.
    """

    num_lag_weeks = _NUM_LAG_WEEKS
    days_per_week = _DAYS_PER_WEEK
    step_size_days = _STEP_SIZE_DAYS

    def __init__(
        self,
        beta_net: nn.Module,
        *,
        gamma: float,
        omega: float,
        rho: float,
        observation_operator: ObservationOperator = _POINT_PREVALENCE,
    ) -> None:
        super().__init__()
        if not isinstance(beta_net, nn.Module):
            raise TypeError(
                "beta_net must be a torch.nn.Module implementing "
                "forward(environment) -> (betas, attention)"
            )
        if observation_operator not in _VALID_OBSERVATION_OPERATORS:
            raise ValueError(
                f"unknown observation_operator {observation_operator!r}; expected one of "
                f"{sorted(_VALID_OBSERVATION_OPERATORS)}"
            )

        gamma_value = _validate_rate("gamma", gamma, strictly_positive=False)
        omega_value = _validate_rate("omega", omega, strictly_positive=False)
        rho_value = _validate_rate("rho", rho, strictly_positive=True)

        self.beta_net = beta_net
        self.register_buffer("gamma", torch.tensor(gamma_value))
        self.register_buffer("omega", torch.tensor(omega_value))
        self.register_buffer("rho", torch.tensor(rho_value))
        self.observation_operator = observation_operator

    def _validate_environment(self, environment: torch.Tensor) -> int:
        _require_floating_tensor("environment", environment)
        if environment.ndim == 3:
            if environment.shape[1] != self.num_lag_weeks or environment.shape[2] <= 0:
                raise ValueError(
                    "weekly environment must have shape (T, 4, F) with F > 0; "
                    f"got {tuple(environment.shape)}"
                )
        elif environment.ndim == 4:
            expected_tail = (self.num_lag_weeks, self.days_per_week, 7)
            if tuple(environment.shape[1:]) != expected_tail:
                raise ValueError(
                    "daily environment must have shape (T, 4, 7, 7); "
                    f"got {tuple(environment.shape)}"
                )
        else:
            raise ValueError(
                "environment must have weekly shape (T, 4, F) or daily shape "
                f"(T, 4, 7, 7); got {tuple(environment.shape)}"
            )
        if environment.shape[0] <= 0:
            raise ValueError("environment trajectory must contain at least one week")
        _require_finite("environment", environment)
        return int(environment.shape[0])

    def _validate_initial_state(
        self,
        initial_state: torch.Tensor,
        environment: torch.Tensor,
    ) -> None:
        _require_floating_tensor("initial_state", initial_state)
        if initial_state.shape != (9,):
            raise ValueError(
                f"initial_state must have shape (9,), got {tuple(initial_state.shape)}"
            )
        if initial_state.device != environment.device:
            raise ValueError(
                "initial_state and environment must share a device, got "
                f"{initial_state.device} and {environment.device}"
            )
        if initial_state.dtype != environment.dtype:
            raise ValueError(
                "initial_state and environment must share a dtype, got "
                f"{initial_state.dtype} and {environment.dtype}"
            )
        _require_finite("initial_state", initial_state)
        if bool((initial_state < 0).any()):
            raise ValueError("initial_state must be non-negative")

    def _validate_module_alignment(self, environment: torch.Tensor) -> None:
        if self.gamma.device != environment.device or self.gamma.dtype != environment.dtype:
            raise ValueError(
                "adapter, beta_net, environment, and initial_state must share device and "
                "floating dtype; move/cast the adapter before calling forward"
            )
        for name, tensor in list(self.beta_net.named_parameters()) + list(
            self.beta_net.named_buffers()
        ):
            if not tensor.is_floating_point():
                continue
            if tensor.device != environment.device or tensor.dtype != environment.dtype:
                raise ValueError(
                    f"beta_net tensor {name!r} is on {tensor.device}/{tensor.dtype}, but "
                    f"environment is on {environment.device}/{environment.dtype}"
                )

    @staticmethod
    def _validate_beta_output(
        beta_output: object,
        *,
        n_weeks: int,
        environment: torch.Tensor,
    ) -> tuple[torch.Tensor, AttentionOutput]:
        if not isinstance(beta_output, tuple) or len(beta_output) != 2:
            raise RuntimeError(
                "beta_net.forward must return exactly the tuple (betas, attention)"
            )
        betas, attention = beta_output
        if not isinstance(betas, torch.Tensor):
            raise RuntimeError(
                f"beta_net betas must be a torch.Tensor, got {type(betas).__name__}"
            )
        if not betas.is_floating_point():
            raise RuntimeError(f"beta_net betas must be floating, got {betas.dtype}")
        if betas.shape != (n_weeks, 3):
            raise RuntimeError(
                "beta_net violated its beta shape contract: expected "
                f"{(n_weeks, 3)}, got {tuple(betas.shape)}"
            )
        if betas.device != environment.device or betas.dtype != environment.dtype:
            raise RuntimeError(
                "beta_net betas must share environment device and dtype; got "
                f"{betas.device}/{betas.dtype} versus "
                f"{environment.device}/{environment.dtype}"
            )
        if not bool(torch.isfinite(betas).all()):
            raise RuntimeError("beta_net produced non-finite betas")
        if not bool((betas > 0).all()):
            raise RuntimeError("beta_net produced betas that are not strictly positive")
        if not isinstance(attention, (torch.Tensor, dict)):
            raise RuntimeError(
                "beta_net attention must be a torch.Tensor or dict, got "
                f"{type(attention).__name__}"
            )
        return betas, attention

    def forward(
        self,
        environment: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> GenericHardRK4Output:
        n_weeks = self._validate_environment(environment)
        self._validate_initial_state(initial_state, environment)
        self._validate_module_alignment(environment)

        beta_output = self.beta_net(environment)
        betas, attention = self._validate_beta_output(
            beta_output,
            n_weeks=n_weeks,
            environment=environment,
        )

        states, terminal, weekly_flow = integrate_sirs(
            betas,
            initial_state,
            self.gamma,
            self.omega,
            days_per_week=self.days_per_week,
            step_size_days=self.step_size_days,
            return_weekly_infection_flow=True,
        )
        incidence = predict_incidence(
            states,
            self.rho,
            self.gamma,
            observation_operator=self.observation_operator,
            days_per_week=self.days_per_week * self.step_size_days,
            weekly_infection_flow=weekly_flow,
        )

        for name, value in (
            ("states", states),
            ("terminal", terminal),
            ("weekly_flow", weekly_flow),
            ("incidence", incidence),
        ):
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"hard-RK4 produced non-finite {name}")

        return GenericHardRK4Output(
            betas=betas,
            states=states,
            terminal=terminal,
            incidence=incidence,
            weekly_flow=weekly_flow,
            attention=attention,
        )


__all__ = [
    "AttentionOutput",
    "GenericHardRK4BetaAdapter",
    "GenericHardRK4Output",
]
