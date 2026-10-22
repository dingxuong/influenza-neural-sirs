"""Smooth daily lag-basis beta network for the fair SIRS representation test.

The network consumes the same frozen daily-weather tensor as the hierarchical
Attention model: ``(weeks, 4 lag weeks, 7 days, weather variables)``.  The
four weekly blocks are *not* averaged.  Instead, all 28 exposure days are
projected onto a fixed, overlapping smooth lag basis before a shared nonlinear
feature encoder and strain-specific positive beta heads are applied.

This is a predictive representation, not a causal distributed-lag estimator.
The fixed basis makes the daily-history information available without treating
an Attention weight as a causal explanation.  It does not use incidence from a
future/validation period, synthetic beta truth, or mechanism labels.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


class _StrainLagBasisHead(nn.Module):
    """One strain-specific nonlinear beta head over a shared lag representation."""

    def __init__(
        self,
        *,
        shared_dim: int,
        hidden_dim: int,
        beta_initializer: float,
        beta_floor: float,
    ) -> None:
        super().__init__()
        if beta_initializer <= beta_floor:
            raise ValueError("beta_initializer must exceed beta_floor")
        self.beta_floor = float(beta_floor)
        # softplus^{-1}(beta_initializer - beta_floor), numerically stable for
        # the fixed positive initial values used by the matched benchmark.
        target = float(beta_initializer - beta_floor)
        raw_initial = target + math.log(-math.expm1(-target))
        self.raw_beta_0 = nn.Parameter(torch.tensor(raw_initial, dtype=torch.get_default_dtype()))
        self.head = nn.Sequential(
            nn.Linear(shared_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, shared: Tensor) -> Tensor:
        baseline = torch.nn.functional.softplus(self.raw_beta_0) + self.beta_floor
        return baseline * torch.exp(self.head(shared))


class DailyLagBasisBetaNet(nn.Module):
    """Daily weather -> three positive weekly beta values via a smooth lag basis.

    Parameters
    ----------
    weather_dim:
        Number of daily weather variables.  The formal synthetic benchmark uses
        seven variables.
    num_lag_basis:
        Number of fixed overlapping Gaussian lag functions across 28 daily
        positions.  Each basis function is normalized across lag days, so its
        projection is a local smooth weighted daily exposure rather than a
        hidden weekly mean.
    shared_dim, branch_hidden_dim:
        Matched-capacity nonlinear encoder dimensions.  The default model has
        11,718 trainable parameters, within 5% of the frozen H-ATT default
        (11,436) used in the completed benchmark.

    Notes
    -----
    The frozen synthetic source orders daily positions from oldest to most
    recent: lag weeks ``[4, 3, 2, 1]`` and calendar offsets ``-34..-7`` from
    the outcome-week end.  ``lag_basis`` preserves that ordering exactly.  The
    module has no access to days after the source-window endpoint.
    """

    num_lag_weeks = 4
    days_per_week = 7
    lag_days = num_lag_weeks * days_per_week
    strain_names = ("H1", "H3", "B")

    def __init__(
        self,
        *,
        weather_dim: int = 7,
        num_lag_basis: int = 6,
        shared_dim: int = 48,
        branch_hidden_dim: int = 48,
        beta_floor: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (("weather_dim", weather_dim), ("num_lag_basis", num_lag_basis),
                            ("shared_dim", shared_dim), ("branch_hidden_dim", branch_hidden_dim)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(beta_floor, (float, int)) or isinstance(beta_floor, bool) or beta_floor <= 0:
            raise ValueError("beta_floor must be strictly positive")
        if num_lag_basis > self.lag_days:
            raise ValueError(f"num_lag_basis may not exceed {self.lag_days}")

        self.weather_dim = int(weather_dim)
        self.num_lag_basis = int(num_lag_basis)
        self.shared_dim = int(shared_dim)
        self.branch_hidden_dim = int(branch_hidden_dim)
        self.beta_floor = float(beta_floor)

        # Fixed, complete, overlapping Gaussian basis.  Every day has positive
        # support, while each basis row sums to one across the 28 available
        # historical days.  Registering it as a non-persistent buffer prevents
        # accidental training of temporal weights and keeps state_dict compact.
        positions = torch.arange(self.lag_days, dtype=torch.float64)
        centers = torch.linspace(0.0, float(self.lag_days - 1), self.num_lag_basis,
                                 dtype=torch.float64)
        spacing = float(self.lag_days - 1) / max(self.num_lag_basis - 1, 1)
        width = max(spacing, 1.0)
        basis = torch.exp(-0.5 * ((positions[None, :] - centers[:, None]) / width) ** 2)
        basis = basis / basis.sum(dim=1, keepdim=True)
        self.register_buffer("lag_basis", basis, persistent=False)

        lag_feature_dim = self.num_lag_basis * self.weather_dim
        self.shared_encoder = nn.Sequential(
            nn.Linear(lag_feature_dim, self.shared_dim),
            nn.Tanh(),
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.Tanh(),
            nn.LayerNorm(self.shared_dim),
        )
        beta_initializers = (0.30, 0.40, 0.35)
        self.strain_heads = nn.ModuleDict({
            strain: _StrainLagBasisHead(
                shared_dim=self.shared_dim,
                hidden_dim=self.branch_hidden_dim,
                beta_initializer=initializer,
                beta_floor=self.beta_floor,
            )
            for strain, initializer in zip(self.strain_names, beta_initializers)
        })

    def parameter_count(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in params if parameter.requires_grad)
        return sum(parameter.numel() for parameter in params)

    def _validate_input(self, x: Tensor) -> None:
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be a torch.Tensor, received {type(x).__name__}")
        expected = (self.num_lag_weeks, self.days_per_week, self.weather_dim)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                "x must have shape (batch, 4 lag weeks, 7 days, "
                f"{self.weather_dim} weather variables); received {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            raise TypeError(f"x must use a floating dtype, received {x.dtype}")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("x must contain only finite values")

    def project_lag_basis(self, x: Tensor) -> Tensor:
        """Return fixed-basis daily features with shape ``(batch, basis, feature)``."""
        self._validate_input(x)
        daily = x.reshape(x.shape[0], self.lag_days, self.weather_dim)
        basis = self.lag_basis.to(dtype=x.dtype, device=x.device)
        return torch.einsum("ql,blf->bqf", basis, daily)

    def forward(self, x: Tensor) -> tuple[Tensor, dict[str, Any]]:
        lag_features = self.project_lag_basis(x)
        shared = self.shared_encoder(lag_features.reshape(x.shape[0], -1))
        betas = torch.cat([self.strain_heads[strain](shared) for strain in self.strain_names], dim=1)
        diagnostics: dict[str, Any] = {
            "kind": "fixed_smooth_daily_lag_basis_not_attention",
            "lag_basis": self.lag_basis.to(dtype=x.dtype, device=x.device),
        }
        return betas, diagnostics


__all__ = ["DailyLagBasisBetaNet"]

