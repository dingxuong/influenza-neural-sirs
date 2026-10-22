"""Matched raw-logit forcing baselines for the Hong Kong Hard-RK4 protocol.

These classes intentionally live outside ``networks.py``.  They provide
predeclared comparator architectures without changing the source hashes used by
the already-launched M2 structural-comparator grid.  Every class returns raw
transmission logits eta and an explicit (or structural-zero) lag-weight tensor;
the trainer remains the sole owner of beta = softplus(eta) + epsilon.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn


STRAIN_NAMES = ("H1", "H3", "B")
BETA_INITIALIZERS = (0.30, 0.40, 0.35)


def _inverse_softplus(value: float) -> float:
    if not value > 0.0:
        raise ValueError("beta initializer must be strictly positive")
    return float(value + math.log(-math.expm1(-value)))


def _checked_calendar_basis(calendar_basis: torch.Tensor) -> torch.Tensor:
    basis = torch.as_tensor(calendar_basis)
    if basis.ndim != 2 or basis.shape[1] != 4 or basis.shape[0] < 2:
        raise ValueError("calendar_basis must have shape (T, 4) with T >= 2")
    if not basis.is_floating_point() or not bool(torch.isfinite(basis).all()):
        raise ValueError("calendar_basis must be a finite floating tensor")
    return basis.detach().clone()


def _checked_amplitudes(values: Sequence[float], *, dtype: torch.dtype) -> torch.Tensor:
    amplitudes = torch.as_tensor(values, dtype=dtype)
    if amplitudes.shape != (2,) or not bool(torch.isfinite(amplitudes).all()) or bool((amplitudes <= 0.0).any()):
        raise ValueError("calendar_harmonic_amplitudes must contain two finite positive values")
    return amplitudes


class _BoundedCalendarMixin:
    calendar_baseline_contract = "bounded_two_harmonic_annual_raw_logit_m1"

    def _init_calendar(self, calendar_basis: torch.Tensor, calendar_harmonic_amplitudes: Sequence[float]) -> None:
        basis = _checked_calendar_basis(calendar_basis)
        self.register_buffer("calendar_basis", basis)
        self.register_buffer(
            "calendar_harmonic_amplitudes",
            _checked_amplitudes(calendar_harmonic_amplitudes, dtype=basis.dtype),
        )
        self.calendar_unconstrained = nn.Parameter(torch.zeros(3, 2, 2, dtype=basis.dtype))

    def bounded_calendar_coefficients(self) -> torch.Tensor:
        raw = self.calendar_unconstrained
        amplitudes = self.calendar_harmonic_amplitudes.to(device=raw.device, dtype=raw.dtype).view(1, 2, 1)
        norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
        eps = torch.finfo(raw.dtype).eps
        safe_scale = amplitudes * torch.tanh(norm / amplitudes) / torch.clamp(norm, min=eps)
        scale = torch.where(norm <= eps, torch.ones_like(safe_scale), safe_scale)
        return raw * scale

    def calendar_raw_logits(self) -> torch.Tensor:
        basis = self.calendar_basis
        coefficients = self.bounded_calendar_coefficients()
        return torch.einsum("thc,shc->ts", basis.reshape(basis.shape[0], 2, 2), coefficients)

    def calendar_metadata(self) -> dict[str, object]:
        return {
            "contract": self.calendar_baseline_contract,
            "basis": "annual_sin_cos_harmonics_1_and_2_from_observation_dates",
            "n_harmonics": 2,
            "harmonic_max_raw_logit_amplitudes": [
                float(value) for value in self.calendar_harmonic_amplitudes.detach().cpu().tolist()
            ],
            "weekly_free_time_forcing_allowed": False,
        }


class CalendarOnlyRawLogitBetaNet(_BoundedCalendarMixin, nn.Module):
    """Calendar-only comparator: three raw-logit intercepts plus bounded M1 terms."""

    beta_architecture = "calendar_only_bounded_two_harmonic_raw_logit"
    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_initializers_per_day = BETA_INITIALIZERS
    lag_weight_semantics = "structural_zero_no_weather_encoder"

    def __init__(self, *, calendar_basis: torch.Tensor, calendar_harmonic_amplitudes=(0.45, 0.25), seq_len: int = 4):
        super().__init__()
        if seq_len != 4:
            raise ValueError("the formal matched baseline contract requires four lag positions")
        self.seq_len = int(seq_len)
        self._init_calendar(calendar_basis, calendar_harmonic_amplitudes)
        self.raw_beta_0 = nn.Parameter(torch.tensor([_inverse_softplus(v) for v in BETA_INITIALIZERS], dtype=self.calendar_basis.dtype))

    def calendar_metadata(self) -> dict[str, object]:
        metadata = super().calendar_metadata()
        metadata.update({"calendar_is_separate_from_weather_attention": False, "weather_encoder": "absent"})
        return metadata

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 3 or x_seq.shape[0] != self.calendar_basis.shape[0] or x_seq.shape[1] != self.seq_len:
            raise ValueError("calendar-only model requires the complete formal (T,4,F) input timeline")
        eta = self.raw_beta_0.view(1, 3) + self.calendar_raw_logits().to(device=x_seq.device, dtype=x_seq.dtype)
        attention = torch.zeros((x_seq.shape[0], 3, self.seq_len), device=x_seq.device, dtype=x_seq.dtype)
        return eta, attention


class _UniformSingleStrainEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, seq_len: int, num_heads: int, attention_dropout: float, beta_initializer: float):
        super().__init__()
        self.feat_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True, dropout=attention_dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)
        self.raw_beta_0 = nn.Parameter(torch.tensor(_inverse_softplus(beta_initializer)))
        self.seq_len = int(seq_len)

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.feat_proj(x_seq) + self.pos_embedding
        attn_out, _ = self.attention(h, h, h)
        h_fused = self.layer_norm(h + attn_out)
        # The ablation removes only the learned scorer/softmax pooling channel.
        h_pooled = h_fused.mean(dim=1)
        raw_logit = self.raw_beta_0 + self.head(h_pooled)
        uniform = torch.full((x_seq.shape[0], self.seq_len), 1.0 / self.seq_len, device=x_seq.device, dtype=x_seq.dtype)
        return raw_logit, uniform


class UniformPoolingCalendarRawLogitBetaNet(_BoundedCalendarMixin, nn.Module):
    """M1-matched weather encoder with uniform, non-learned lag pooling."""

    beta_architecture = "independent_strain_weather_self_attention_uniform_lag_pooling_plus_calendar_m1"
    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_initializers_per_day = BETA_INITIALIZERS
    lag_weight_semantics = "fixed_uniform_pooling_not_attribution"

    def __init__(self, input_dim: int, hidden_dim: int = 64, seq_len: int = 4, num_heads: int = 1, attention_dropout: float = 0.0, *, calendar_basis: torch.Tensor, calendar_harmonic_amplitudes=(0.45, 0.25)):
        super().__init__()
        if seq_len != 4:
            raise ValueError("the formal matched baseline contract requires four lag positions")
        self.seq_len = int(seq_len)
        self.branches = nn.ModuleDict({
            strain: _UniformSingleStrainEncoder(input_dim, hidden_dim, seq_len, num_heads, attention_dropout, beta0)
            for strain, beta0 in zip(STRAIN_NAMES, BETA_INITIALIZERS)
        })
        self._init_calendar(calendar_basis, calendar_harmonic_amplitudes)

    def calendar_metadata(self) -> dict[str, object]:
        metadata = super().calendar_metadata()
        metadata.update({"calendar_is_separate_from_weather_attention": True, "lag_pooling": "uniform_mean", "learned_temporal_scorer": False})
        return metadata

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 3 or x_seq.shape[1] != self.seq_len or x_seq.shape[0] != self.calendar_basis.shape[0]:
            raise ValueError("uniform-pooling model requires the complete formal (T,4,F) input timeline")
        columns, attention = [], []
        for strain in STRAIN_NAMES:
            raw, weights = self.branches[strain](x_seq)
            columns.append(raw)
            attention.append(weights)
        weather = torch.cat(columns, dim=1)
        eta = weather + self.calendar_raw_logits().to(device=weather.device, dtype=weather.dtype)
        return eta, torch.stack(attention, dim=1)


class FourierDateOnlyRawLogitBetaNet(nn.Module):
    """Low-dimensional date-only six-harmonic raw-logit forcing comparator."""

    beta_architecture = "date_only_six_harmonic_fourier_raw_logit"
    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_initializers_per_day = BETA_INITIALIZERS
    lag_weight_semantics = "structural_zero_date_only"

    def __init__(self, *, dates: torch.Tensor, n_harmonics: int = 6, seq_len: int = 4):
        super().__init__()
        if n_harmonics != 6:
            raise ValueError("the predeclared matched comparator fixes six annual harmonics")
        if seq_len != 4:
            raise ValueError("the formal matched baseline contract requires four lag positions")
        day = torch.as_tensor(dates)
        if day.ndim != 1 or day.numel() < 2 or not day.is_floating_point() or not bool(torch.isfinite(day).all()):
            raise ValueError("dates must be a finite one-dimensional floating day-number vector")
        phase = 2.0 * torch.pi * day / 365.2425
        basis = torch.stack([fn(h * phase) for h in range(1, n_harmonics + 1) for fn in (torch.sin, torch.cos)], dim=1)
        self.register_buffer("fourier_basis", basis.detach().clone())
        self.n_harmonics = int(n_harmonics)
        self.seq_len = int(seq_len)
        self.raw_beta_0 = nn.Parameter(torch.tensor([_inverse_softplus(v) for v in BETA_INITIALIZERS], dtype=basis.dtype))
        self.coefficients = nn.Parameter(torch.zeros(3, basis.shape[1], dtype=basis.dtype))

    def calendar_metadata(self) -> dict[str, object]:
        return {"contract": "unbounded_six_harmonic_date_only_raw_logit_baseline", "basis": "annual_sin_cos_harmonics_1_to_6_from_observation_dates", "n_harmonics": self.n_harmonics, "weekly_free_time_forcing_allowed": False, "weather_encoder": "absent"}

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 3 or x_seq.shape[0] != self.fourier_basis.shape[0] or x_seq.shape[1] != self.seq_len:
            raise ValueError("date-only Fourier model requires the complete formal (T,4,F) input timeline")
        eta = self.raw_beta_0.view(1, 3) + self.fourier_basis.to(device=x_seq.device, dtype=x_seq.dtype) @ self.coefficients.to(device=x_seq.device, dtype=x_seq.dtype).T
        attention = torch.zeros((x_seq.shape[0], 3, self.seq_len), device=x_seq.device, dtype=x_seq.dtype)
        return eta, attention
