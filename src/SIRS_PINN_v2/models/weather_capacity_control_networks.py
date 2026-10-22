"""Network variants for weather-information and capacity-control experiments.

The variants preserve the audited raw-logit/softplus contract used by the
Hong-Kong Hard--RK4 reconstruction runner.  They are deliberately separate
from the frozen primary implementation so previously archived runs remain
byte-for-byte reproducible.
"""
from __future__ import annotations

import torch
from torch import nn

from SIRS_PINN_v2.models.matched_baseline_networks import (
    BETA_INITIALIZERS,
    STRAIN_NAMES,
    _BoundedCalendarMixin,
    _inverse_softplus,
)
from SIRS_PINN_v2.models.networks import IndependentStrainCalendarRawLogitBetaNet


class ParameterMatchedCalendarRawLogitBetaNet(IndependentStrainCalendarRawLogitBetaNet):
    """Calendar-only network with exactly the primary weather model capacity.

    The class keeps the same three independent attention branches, hidden width,
    attention block, head, and bounded annual calendar term as the primary
    weather-plus-calendar model.  Its branch input is a deterministic calendar
    sequence padded to the weather input width; observed weather values never
    enter the forward pass.  This makes parameter count and optimization
    machinery comparable while removing weather information from the input.
    """

    beta_architecture = "parameter_matched_calendar_only_primary_weather_capacity"
    lag_weight_semantics = "calendar_sequence_attention_not_weather_lag_attribution"

    def __init__(self, *, input_dim: int, calendar_basis: torch.Tensor, hidden_dim: int = 64,
                 seq_len: int = 4, num_heads: int = 1, attention_dropout: float = 0.0,
                 calendar_harmonic_amplitudes=(0.45, 0.25)):
        if input_dim < 4:
            raise ValueError("primary weather input width must be at least four")
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            seq_len=seq_len,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            calendar_basis=calendar_basis,
            calendar_harmonic_amplitudes=calendar_harmonic_amplitudes,
        )
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self.calendar_sequence_width = 4

    def calendar_metadata(self) -> dict[str, object]:
        metadata = super().calendar_metadata()
        metadata.update({
            "weather_encoder": "same_parameter_count_as_primary_but_not_connected_to_observed_weather",
            "capacity_control": True,
            "calendar_sequence_input": "two-harmonic calendar basis repeated across four lag positions and zero-padded",
        })
        return metadata

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 3 or x_seq.shape[1] != self.seq_len or x_seq.shape[0] != self.calendar_basis.shape[0]:
            raise ValueError("parameter-matched calendar model requires the complete formal (T,4,F) timeline")
        t = x_seq.shape[0]
        basis = self.calendar_basis.to(device=x_seq.device, dtype=x_seq.dtype)
        calendar_tokens = basis[:, None, :].expand(t, self.seq_len, basis.shape[1])
        if self.input_dim > basis.shape[1]:
            padding = torch.zeros((t, self.seq_len, self.input_dim - basis.shape[1]), device=x_seq.device, dtype=x_seq.dtype)
            calendar_tokens = torch.cat((calendar_tokens, padding), dim=-1)
        else:
            calendar_tokens = calendar_tokens[..., :self.input_dim]
        return super().forward(calendar_tokens)


class LowDimensionalWeatherRawLogitBetaNet(_BoundedCalendarMixin, nn.Module):
    """Low-dimensional linear four-week weather map in raw-logit space.

    The map uses one coefficient for each strain, lag token and standardized
    weather feature, plus the same bounded two-harmonic calendar term.  It is a
    deliberately low-capacity weather comparator, not a parameter-matched model.
    """

    beta_architecture = "low_dimensional_linear_four_week_weather_plus_calendar_raw_logit"
    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_initializers_per_day = BETA_INITIALIZERS
    lag_weight_semantics = "not_applicable_linear_weather_coefficients"

    def __init__(self, *, input_dim: int, calendar_basis: torch.Tensor, hidden_dim: int = 64,
                 seq_len: int = 4, num_heads: int = 1, attention_dropout: float = 0.0,
                 calendar_harmonic_amplitudes=(0.45, 0.25)):
        super().__init__()
        if seq_len != 4:
            raise ValueError("the formal weather-control contract requires four lag positions")
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self._init_calendar(calendar_basis, calendar_harmonic_amplitudes)
        self.raw_beta_0 = nn.Parameter(torch.tensor(
            [_inverse_softplus(v) for v in BETA_INITIALIZERS], dtype=self.calendar_basis.dtype
        ))
        self.weather_coefficients = nn.Parameter(
            torch.zeros(3, self.seq_len, self.input_dim, dtype=self.calendar_basis.dtype)
        )

    def calendar_metadata(self) -> dict[str, object]:
        metadata = super().calendar_metadata()
        metadata.update({
            "weather_encoder": "linear_flattened_lag_weather_map",
            "capacity_control": False,
            "weather_parameter_count": int(self.weather_coefficients.numel()),
            "learned_temporal_scorer": False,
        })
        return metadata

    def forward(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 3 or x_seq.shape[1] != self.seq_len or x_seq.shape[0] != self.calendar_basis.shape[0] or x_seq.shape[2] != self.input_dim:
            raise ValueError("low-dimensional weather model requires the complete formal (T,4,F) input timeline")
        weather = torch.einsum("tlf,slf->ts", x_seq, self.weather_coefficients)
        eta = self.raw_beta_0.view(1, 3) + weather + self.calendar_raw_logits().to(device=x_seq.device, dtype=x_seq.dtype)
        attention = torch.zeros((x_seq.shape[0], 3, self.seq_len), device=x_seq.device, dtype=x_seq.dtype)
        return eta, attention


