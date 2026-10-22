"""Hierarchical day-within-week attention for weekly transmission-rate fitting.

The input contract follows ``daily_multiscale_v2``: ``x`` has shape
``(batch, 4 lag weeks, 7 days, 7 weather variables)`` and lag weeks are ordered
``[4, 3, 2, 1]`` (oldest to most recent). A shared pointwise daily encoder is
followed by a shared residual within-week Conv1d encoder, allowing the model to
represent local patterns such as sustained humidity or consecutive cooling.
Each strain then owns independent day- and week-scoring modules and an
independent beta head.

The returned attention weights are intended only for pooling diagnostics and
model auditing. They must not be interpreted as causal evidence or as a
substitute for the planned SHAP, perturbation/occlusion, and symbolic-regression
analyses.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class _WithinWeekTemporalEncoder(nn.Module):
    """Shared lightweight residual Conv1d over the seven days of each week."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=1,
        )
        self.activation = nn.Tanh()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, encoded_days: Tensor) -> Tensor:
        batch_size, num_weeks, days_per_week, hidden_dim = encoded_days.shape
        flattened = encoded_days.reshape(
            batch_size * num_weeks,
            days_per_week,
            hidden_dim,
        )
        temporal_input = flattened.transpose(1, 2)
        temporal_update = self.conv(temporal_input).transpose(1, 2)
        temporal_update = self.dropout(self.activation(temporal_update))
        fused = self.layer_norm(flattened + temporal_update)
        return fused.reshape(
            batch_size,
            num_weeks,
            days_per_week,
            hidden_dim,
        )


class _StrainHierarchicalAttentionBranch(nn.Module):
    """Strain-specific hierarchical scorers and positive-beta prediction head."""

    def __init__(
        self,
        hidden_dim: int,
        score_hidden_dim: int,
        beta_hidden_dim: int,
        beta_initializer: float,
        beta_floor: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.day_scorer = nn.Sequential(
            nn.Linear(hidden_dim, score_hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(score_hidden_dim, 1),
        )
        self.week_scorer = nn.Sequential(
            nn.Linear(hidden_dim, score_hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(score_hidden_dim, 1),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(hidden_dim, beta_hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(beta_hidden_dim, 1),
            nn.Tanh(),
        )

        # Parameterize the baseline through softplus so optimization cannot make
        # beta negative. The inverse-softplus initialization preserves the
        # familiar H1/H3/B starting values of 0.30/0.40/0.35.
        raw_initializer = math.log(math.expm1(beta_initializer))
        self.raw_beta_0 = nn.Parameter(torch.tensor(raw_initializer))
        self.beta_floor = float(beta_floor)

    def forward(
        self,
        encoded_days: Tensor,
        week_position: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        day_logits = self.day_scorer(encoded_days).squeeze(-1)
        day_attention = torch.softmax(day_logits, dim=2)
        weekly_embeddings = torch.sum(
            encoded_days * day_attention.unsqueeze(-1),
            dim=2,
        )
        weekly_embeddings = weekly_embeddings + week_position

        week_logits = self.week_scorer(weekly_embeddings).squeeze(-1)
        week_attention = torch.softmax(week_logits, dim=1)
        pooled = torch.sum(
            weekly_embeddings * week_attention.unsqueeze(-1),
            dim=1,
        )

        perturbation = self.beta_head(pooled)
        positive_beta_0 = F.softplus(self.raw_beta_0) + self.beta_floor
        beta = positive_beta_0 * torch.exp(perturbation)
        return beta, day_attention, week_attention


class HierarchicalDailyAttentionBetaNet(nn.Module):
    """Map daily weather windows to three positive strain-specific betas.

    Parameters
    ----------
    weather_dim:
        Number of daily weather variables. The ``daily_multiscale_v2`` contract
        fixes this at seven.
    hidden_dim:
        Width of the shared daily and local temporal representation.
    score_hidden_dim:
        Hidden width of each strain-specific day and week scorer.
    beta_hidden_dim:
        Hidden width of each strain-specific beta head.
    beta_floor:
        Strictly positive numerical floor added to each learned beta baseline.
    dropout:
        Dropout probability used in the local temporal residual and each
        strain-specific scorer/head. Defaults to zero for deterministic fitting.

    Notes
    -----
    ``forward`` keeps the existing beta-network convention of returning
    ``(betas, attention)``. Here ``attention`` is a dictionary because the
    hierarchy has multiple useful resolutions:

    - ``attention["day"]``: conditional day weights, shape ``(B, 3, 4, 7)``;
    - ``attention["week"]``: lag-week weights, shape ``(B, 3, 4)``;
    - ``attention["effective_day"]``: joint weights computed exactly as
      ``week[..., None] * day``, shape ``(B, 3, 4, 7)`` and summing to one over
      all 28 lagged days for each sample and strain.

    Strain order is H1, H3, B. All attention values are auxiliary pooling
    diagnostics, not causal or mechanistic evidence.
    """

    strain_names = ("H1", "H3", "B")
    lag_week_order = (4, 3, 2, 1)
    beta_architecture = "hierarchical_daily_attention"
    num_lag_weeks = 4
    days_per_week = 7

    def __init__(
        self,
        weather_dim: int = 7,
        hidden_dim: int = 32,
        score_hidden_dim: int = 16,
        beta_hidden_dim: int = 32,
        beta_floor: float = 1e-8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if weather_dim != 7:
            raise ValueError(
                "daily_multiscale_v2 requires weather_dim=7; "
                f"received {weather_dim}"
            )
        if min(hidden_dim, score_hidden_dim, beta_hidden_dim) <= 0:
            raise ValueError("all hidden dimensions must be positive")
        if beta_floor <= 0.0:
            raise ValueError("beta_floor must be strictly positive")
        if not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a real number in [0, 1)")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1); received {dropout}")

        self.weather_dim = int(weather_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_probability = float(dropout)

        # This is deliberately the only pointwise feature encoder: all strains
        # see the same daily representation and shared local temporal patterns
        # before their independent hierarchical scorers.
        self.daily_encoder = nn.Sequential(
            nn.Linear(self.weather_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
        )
        self.day_position = nn.Parameter(
            torch.randn(1, 1, self.days_per_week, hidden_dim) * 0.02
        )
        self.week_position = nn.Parameter(
            torch.randn(1, self.num_lag_weeks, hidden_dim) * 0.02
        )
        self.input_dropout = nn.Dropout(self.dropout_probability)
        self.local_temporal_encoder = _WithinWeekTemporalEncoder(
            hidden_dim=hidden_dim,
            dropout=self.dropout_probability,
        )

        beta_initializers = (0.30, 0.40, 0.35)
        self.strain_branches = nn.ModuleDict(
            {
                strain: _StrainHierarchicalAttentionBranch(
                    hidden_dim=hidden_dim,
                    score_hidden_dim=score_hidden_dim,
                    beta_hidden_dim=beta_hidden_dim,
                    beta_initializer=beta_initializer,
                    beta_floor=beta_floor,
                    dropout=self.dropout_probability,
                )
                for strain, beta_initializer in zip(
                    self.strain_names,
                    beta_initializers,
                )
            }
        )

    def parameter_count(self, trainable_only: bool = True) -> int:
        """Return the scalar parameter count for architecture-size auditing."""
        parameters = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)

    def _validate_input(self, x: Tensor) -> None:
        if not isinstance(x, Tensor):
            raise TypeError(f"x must be a torch.Tensor, received {type(x).__name__}")
        expected_tail = (
            self.num_lag_weeks,
            self.days_per_week,
            self.weather_dim,
        )
        if x.ndim != 4 or tuple(x.shape[1:]) != expected_tail:
            raise ValueError(
                "x must have shape (batch, 4 lag weeks, 7 days, "
                f"7 weather variables); received {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            raise TypeError(f"x must use a floating dtype, received {x.dtype}")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("x must contain only finite values")

    def forward_strain(
        self,
        encoded_days: Tensor,
        strain: str,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluate one independent strain branch on shared daily embeddings."""
        if strain not in self.strain_branches:
            raise ValueError(
                f"unknown strain {strain!r}; expected one of {self.strain_names}"
            )
        return self.strain_branches[strain](encoded_days, self.week_position)

    def forward(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        self._validate_input(x)
        encoded_days = self.daily_encoder(x) + self.day_position
        encoded_days = self.input_dropout(encoded_days)
        encoded_days = self.local_temporal_encoder(encoded_days)

        beta_columns = []
        day_attention_by_strain = []
        week_attention_by_strain = []
        for strain in self.strain_names:
            beta, day_attention, week_attention = self.forward_strain(
                encoded_days,
                strain,
            )
            beta_columns.append(beta)
            day_attention_by_strain.append(day_attention)
            week_attention_by_strain.append(week_attention)

        betas = torch.cat(beta_columns, dim=1)
        day_attention = torch.stack(day_attention_by_strain, dim=1)
        week_attention = torch.stack(week_attention_by_strain, dim=1)
        attention = {
            "day": day_attention,
            "week": week_attention,
            "effective_day": week_attention.unsqueeze(-1) * day_attention,
        }
        return betas, attention
