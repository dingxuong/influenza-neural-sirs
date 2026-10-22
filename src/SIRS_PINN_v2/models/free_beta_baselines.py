"""Free time-varying transmission-rate baselines for the Hong Kong Hard-RK4 study.

These models intentionally ignore the supplied weather tensor while retaining its time
axis.  They emit one raw rate score (eta) per week and strain; the shared
multiple-shooting trainer applies the same single softplus transform and SIRS/RK4
contract used by the weather-conditioned M1 model.

They are structural comparators, not alternative estimates of a true beta path.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


STRAIN_NAMES = ("H1", "H3", "B")
BETA_INITIALIZERS = (0.30, 0.40, 0.35)


def _inverse_softplus(value: float) -> float:
    if not value > 0.0:
        raise ValueError("value must be strictly positive")
    return float(value + math.log(-math.expm1(-value)))


def clamped_uniform_cubic_bspline_basis(n_weeks: int, n_basis: int) -> torch.Tensor:
    """Return a fixed (T,K) clamped uniform cubic B-spline design matrix.

    The construction has no outcome-derived tuning.  Rows sum to one up to
    floating-point tolerance, and the final endpoint is assigned to the final
    basis function as required by the clamped basis convention.
    """
    degree = 3
    if not isinstance(n_weeks, int) or n_weeks < 2:
        raise ValueError("n_weeks must be an integer >= 2")
    if not isinstance(n_basis, int) or n_basis < degree + 1:
        raise ValueError("n_basis must be an integer >= 4 for a cubic spline")

    n_internal = n_basis - degree - 1
    internal = torch.linspace(0.0, 1.0, n_internal + 2, dtype=torch.float64)[1:-1]
    knots = torch.cat((torch.zeros(degree + 1, dtype=torch.float64), internal, torch.ones(degree + 1, dtype=torch.float64)))
    t = torch.linspace(0.0, 1.0, n_weeks, dtype=torch.float64)

    # Degree-zero basis, followed by Cox-de Boor recursion.
    basis = torch.zeros((n_weeks, n_basis), dtype=torch.float64)
    for i in range(n_basis):
        basis[:, i] = ((t >= knots[i]) & (t < knots[i + 1])).to(torch.float64)
    basis[-1, :] = 0.0
    basis[-1, -1] = 1.0

    for p in range(1, degree + 1):
        updated = torch.zeros_like(basis)
        for i in range(n_basis):
            left_denom = knots[i + p] - knots[i]
            if float(left_denom) > 0.0:
                updated[:, i] += ((t - knots[i]) / left_denom) * basis[:, i]
            if i + 1 < n_basis:
                right_denom = knots[i + p + 1] - knots[i + 1]
                if float(right_denom) > 0.0:
                    updated[:, i] += ((knots[i + p + 1] - t) / right_denom) * basis[:, i + 1]
        basis = updated

    # The recursion defines the final endpoint as zero under half-open degree-0
    # intervals; restore the conventional clamped endpoint exactly.
    basis[-1, :] = 0.0
    basis[-1, -1] = 1.0
    if not bool(torch.isfinite(basis).all()) or not bool((basis >= -1e-12).all()):
        raise RuntimeError("invalid spline basis")
    if not bool(torch.allclose(basis.sum(dim=1), torch.ones(n_weeks, dtype=torch.float64), atol=1e-10, rtol=1e-10)):
        raise RuntimeError("cubic B-spline basis rows must sum to one")
    return basis


class CubicSplineRawLogitBetaNet(nn.Module):
    """Independent per-strain cubic-spline eta(t) comparator.

    A common fixed time basis is used, but every strain owns its own coefficient
    vector.  The model receives the complete environmental tensor only so it can
    be trained through the identical reconstruction API; it does not inspect any
    weather or calendar value.
    """

    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_architecture = "independent_strain_free_cubic_bspline_time_forcing"
    beta_initializers_per_day = BETA_INITIALIZERS
    input_semantics = "time_axis_only; weather_and_calendar_values_unused"

    def __init__(self, n_weeks: int, n_basis: int = 18) -> None:
        super().__init__()
        basis = clamped_uniform_cubic_bspline_basis(n_weeks, n_basis)
        self.register_buffer("basis", basis)
        self.raw_beta_0 = nn.Parameter(torch.tensor([_inverse_softplus(v) for v in BETA_INITIALIZERS], dtype=torch.float64))
        self.coefficients = nn.Parameter(torch.zeros((n_basis, len(STRAIN_NAMES)), dtype=torch.float64))
        self.n_weeks = int(n_weeks)
        self.n_basis = int(n_basis)

    def metadata(self) -> dict[str, object]:
        return {
            "time_basis": "fixed_clamped_uniform_cubic_bspline",
            "n_weeks": self.n_weeks,
            "n_basis": self.n_basis,
            "free_parameters": int(self.coefficients.numel() + self.raw_beta_0.numel()),
            "weather_or_calendar_values_used": False,
            "positivity_transform": "trainer_owned_softplus_plus_epsilon_once",
        }

    def forward(self, environment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if environment.ndim != 3 or environment.shape[0] != self.n_weeks:
            raise ValueError("spline comparator requires the complete canonical T-week tensor")
        basis = self.basis.to(device=environment.device, dtype=environment.dtype)
        eta = basis @ self.coefficients.to(device=environment.device, dtype=environment.dtype)
        eta = eta + self.raw_beta_0.to(device=environment.device, dtype=environment.dtype).view(1, 3)
        attention = torch.zeros((self.n_weeks, 3, 0), device=environment.device, dtype=environment.dtype)
        return eta, attention


class WeeklyRandomWalkRawLogitBetaNet(nn.Module):
    """Weekly-free eta(t) comparator regularised externally by first differences.

    The companion runner applies the existing trainer's penalty to physical
    beta-week first differences.  This is a frequentist, random-walk-like
    smoothness baseline, not a Bayesian posterior model.
    """

    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_architecture = "independent_strain_weekly_free_raw_logit_time_forcing_rw1_penalized"
    beta_initializers_per_day = BETA_INITIALIZERS
    input_semantics = "time_axis_only; weather_and_calendar_values_unused"

    def __init__(self, n_weeks: int) -> None:
        super().__init__()
        if not isinstance(n_weeks, int) or n_weeks < 2:
            raise ValueError("n_weeks must be an integer >= 2")
        initial = torch.tensor([_inverse_softplus(v) for v in BETA_INITIALIZERS], dtype=torch.float64).view(1, 3)
        self.raw_eta = nn.Parameter(initial.repeat(n_weeks, 1))
        self.n_weeks = int(n_weeks)

    def metadata(self) -> dict[str, object]:
        return {
            "time_basis": "one_unconstrained_raw_logit_per_week_per_strain",
            "n_weeks": self.n_weeks,
            "free_parameters": int(self.raw_eta.numel()),
            "weather_or_calendar_values_used": False,
            "positivity_transform": "trainer_owned_softplus_plus_epsilon_once",
            "roughness_penalty": "external first-difference penalty on physical beta path",
        }

    def forward(self, environment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if environment.ndim != 3 or environment.shape[0] != self.n_weeks:
            raise ValueError("weekly-free comparator requires the complete canonical T-week tensor")
        eta = self.raw_eta.to(device=environment.device, dtype=environment.dtype)
        attention = torch.zeros((self.n_weeks, 3, 0), device=environment.device, dtype=environment.dtype)
        return eta, attention
