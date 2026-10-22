"""
网络结构：独立 SIRS 状态网络 (StateNet) + 时滞注意力驱动的 beta(t) 网络 (AttentionBetaNet)。

迁移自 code2/independent_pinn2_q1.ipynb 主训练 cell 第 6 节，结构与初始化完全保持一致。
"""
import torch
import torch.nn as nn


class StateNet(nn.Module):
    """t -> 9 维状态 (S_H1,S_H3,S_B,I_H1,I_H3,I_B,R_H1,R_H3,R_B)，逐毒株 softmax 保证 S+I+R=1。"""

    def __init__(self, hidden_dim=128, num_layers=5):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, 9)]
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        out = self.net(t)
        h1_states = torch.softmax(out[:, 0::3], dim=1)
        h3_states = torch.softmax(out[:, 1::3], dim=1)
        b_states = torch.softmax(out[:, 2::3], dim=1)
        return torch.cat([
            h1_states[:, 0:1], h3_states[:, 0:1], b_states[:, 0:1],
            h1_states[:, 1:2], h3_states[:, 1:2], b_states[:, 1:2],
            h1_states[:, 2:3], h3_states[:, 2:3], b_states[:, 2:3],
        ], dim=1)


class AttentionBetaNet(nn.Module):
    """环境滑窗序列 (n, seq_len, input_dim) -> 逐毒株 beta(t)，经单头自注意力做时滞池化。"""

    def __init__(self, input_dim, hidden_dim=64, seq_len=4, num_heads=1, attention_dropout=0.1):
        super().__init__()
        self.feat_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads,
                                               batch_first=True, dropout=attention_dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.temporal_scorer = nn.Sequential(
            nn.Linear(hidden_dim, 16), nn.Tanh(), nn.Linear(16, 1)
        )
        self.beta_0 = nn.Parameter(torch.tensor([0.30, 0.40, 0.35]))
        self.fc_h1 = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
        self.fc_h3 = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())
        self.fc_b = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, x_seq):
        h = self.feat_proj(x_seq)
        h = h + self.pos_embedding
        attn_out, _ = self.attention(h, h, h)
        h_fused = self.layer_norm(h + attn_out)
        time_scores = self.temporal_scorer(h_fused)
        temporal_weights = torch.softmax(time_scores, dim=1)
        h_pooled = torch.sum(h_fused * temporal_weights, dim=1)
        p_h1 = self.fc_h1(h_pooled)
        p_h3 = self.fc_h3(h_pooled)
        p_b = self.fc_b(h_pooled)
        perturbation = torch.cat([p_h1, p_h3, p_b], dim=1)
        betas = self.beta_0 * torch.exp(1.0 * perturbation)
        return betas, temporal_weights.squeeze(-1)


class _SingleStrainAttentionBetaEncoder(nn.Module):
    """One fully independent temporal encoder producing one strain-specific beta."""

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        seq_len=4,
        num_heads=1,
        attention_dropout=0.1,
        beta_0=0.30,
    ):
        super().__init__()
        self.feat_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=attention_dropout,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.temporal_scorer = nn.Sequential(
            nn.Linear(hidden_dim, 16), nn.Tanh(), nn.Linear(16, 1)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh()
        )
        self.beta_0 = nn.Parameter(torch.tensor(float(beta_0)))

    def forward(self, x_seq):
        h = self.feat_proj(x_seq)
        h = h + self.pos_embedding
        attn_out, _ = self.attention(h, h, h)
        h_fused = self.layer_norm(h + attn_out)
        time_scores = self.temporal_scorer(h_fused)
        temporal_weights = torch.softmax(time_scores, dim=1)
        h_pooled = torch.sum(h_fused * temporal_weights, dim=1)
        perturbation = self.head(h_pooled)
        beta = self.beta_0 * torch.exp(perturbation)
        return beta, temporal_weights.squeeze(-1)


class IndependentStrainAttentionBetaNet(nn.Module):
    """Three independent attention encoders with the AttentionBetaNet API.

    Every strain owns its feature projection, positional embedding, attention,
    layer normalization, temporal scorer, prediction head, and scalar beta_0.
    ``forward`` returns betas with shape ``(n, 3)`` and auditable temporal
    weights with shape ``(n, 3, seq_len)`` ordered as H1, H3, and B.
    """

    strain_names = ("H1", "H3", "B")
    beta_architecture = "independent_strain"

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        seq_len=4,
        num_heads=1,
        attention_dropout=0.1,
    ):
        super().__init__()
        beta_initializers = (0.30, 0.40, 0.35)
        self.branches = nn.ModuleDict({
            strain: _SingleStrainAttentionBetaEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                seq_len=seq_len,
                num_heads=num_heads,
                attention_dropout=attention_dropout,
                beta_0=beta_0,
            )
            for strain, beta_0 in zip(self.strain_names, beta_initializers)
        })

    def forward_strain(self, x_seq, strain):
        """Evaluate exactly one strain branch without touching sibling branches."""
        if strain not in self.branches:
            raise ValueError(
                f"unknown strain {strain!r}; expected one of {self.strain_names}"
            )
        return self.branches[strain](x_seq)

    def forward(self, x_seq):
        beta_columns = []
        attention_by_strain = []
        for strain in self.strain_names:
            beta, temporal_weights = self.forward_strain(x_seq, strain)
            beta_columns.append(beta)
            attention_by_strain.append(temporal_weights)
        betas = torch.cat(beta_columns, dim=1)
        attention = torch.stack(attention_by_strain, dim=1)
        return betas, attention


class _SingleStrainRawLogitBetaEncoder(nn.Module):
    """Independent temporal encoder whose output is a raw beta logit.

    Positivity is deliberately *not* applied here.  The dedicated reconstruction
    trainer owns the one and only softplus transformation, making the
    parameterization auditable and preventing accidental double transforms.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        seq_len=4,
        num_heads=1,
        attention_dropout=0.1,
        beta_initializer=0.30,
    ):
        super().__init__()
        if not float(beta_initializer) > 0.0:
            raise ValueError("beta_initializer must be strictly positive")
        self.feat_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=attention_dropout,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.temporal_scorer = nn.Sequential(
            nn.Linear(hidden_dim, 16), nn.Tanh(), nn.Linear(16, 1)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1), nn.Tanh()
        )
        # At initialization perturbation is exactly zero, so one explicit
        # softplus in the trainer recovers the declared physical beta baseline.
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)
        beta0 = torch.tensor(float(beta_initializer))
        self.raw_beta_0 = nn.Parameter(beta0 + torch.log(-torch.expm1(-beta0)))

    def forward(self, x_seq):
        h = self.feat_proj(x_seq)
        h = h + self.pos_embedding
        attn_out, _ = self.attention(h, h, h)
        h_fused = self.layer_norm(h + attn_out)
        time_scores = self.temporal_scorer(h_fused)
        temporal_weights = torch.softmax(time_scores, dim=1)
        h_pooled = torch.sum(h_fused * temporal_weights, dim=1)
        perturbation = self.head(h_pooled)
        return self.raw_beta_0 + perturbation, temporal_weights.squeeze(-1)


class IndependentStrainRawLogitBetaNet(nn.Module):
    """Independent-strain temporal attention network with raw beta logits.

    This is a versioned reconstruction-only counterpart to
    :class:`IndependentStrainAttentionBetaNet`.  It returns unconstrained raw
    logits with shape ``(T, 3)`` and attention weights with shape
    ``(T, 3, seq_len)``.  Consumers must apply exactly one
    ``softplus(raw_logits) + epsilon`` transformation before RK4 integration.
    """

    strain_names = ("H1", "H3", "B")
    beta_architecture = "independent_strain"
    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_initializers_per_day = (0.30, 0.40, 0.35)

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        seq_len=4,
        num_heads=1,
        attention_dropout=0.1,
    ):
        super().__init__()
        self.branches = nn.ModuleDict({
            strain: _SingleStrainRawLogitBetaEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                seq_len=seq_len,
                num_heads=num_heads,
                attention_dropout=attention_dropout,
                beta_initializer=beta_0,
            )
            for strain, beta_0 in zip(self.strain_names, self.beta_initializers_per_day)
        })

    def forward_strain(self, x_seq, strain):
        if strain not in self.branches:
            raise ValueError(
                f"unknown strain {strain!r}; expected one of {self.strain_names}"
            )
        return self.branches[strain](x_seq)

    def forward(self, x_seq):
        raw_columns = []
        attention_by_strain = []
        for strain in self.strain_names:
            raw_logit, temporal_weights = self.forward_strain(x_seq, strain)
            raw_columns.append(raw_logit)
            attention_by_strain.append(temporal_weights)
        return torch.cat(raw_columns, dim=1), torch.stack(attention_by_strain, dim=1)





class IndependentStrainCalendarRawLogitBetaNet(IndependentStrainRawLogitBetaNet):
    """Weather-attention raw-logit beta network plus a tightly bounded calendar baseline.

    The weather pathway and its lag-attention mechanism are exactly the audited
    :class:`IndependentStrainRawLogitBetaNet` pathway.  A separate, additive
    two-harmonic annual calendar term is added *only* in raw-beta-logit space:

    ``eta_k(t) = eta_weather,k(t) + eta_calendar,k(t)``.

    Calendar coefficients are bounded harmonic-by-harmonic, so this is not a
    free weekly time-forcing/interpolation channel.  It represents low-
    dimensional recurrent seasonality that may remain after the observed
    weather covariates, while preserving a clean weather-only attention output.
    Physical beta positivity still belongs exclusively to the reconstruction
    trainer's one ``softplus(raw_logit)`` transformation.
    """

    beta_output_semantics = "raw_beta_logits_softplus_v2"
    beta_architecture = "independent_strain_weather_attention_plus_calendar_m1"
    calendar_baseline_contract = "bounded_two_harmonic_annual_raw_logit_m1"

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        seq_len=4,
        num_heads=1,
        attention_dropout=0.1,
        *,
        calendar_basis,
        calendar_harmonic_amplitudes=(0.45, 0.25),
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            seq_len=seq_len,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
        )
        basis = torch.as_tensor(calendar_basis)
        if basis.ndim != 2 or basis.shape[1] != 4 or basis.shape[0] < 2:
            raise ValueError("calendar_basis must have shape (T,4) with T >= 2")
        if not basis.is_floating_point() or not bool(torch.isfinite(basis).all()):
            raise ValueError("calendar_basis must be a finite floating tensor")
        amplitudes = torch.as_tensor(calendar_harmonic_amplitudes, dtype=basis.dtype)
        if amplitudes.shape != (2,) or not bool(torch.isfinite(amplitudes).all()) or bool((amplitudes <= 0.0).any()):
            raise ValueError("calendar_harmonic_amplitudes must contain two finite positive values")
        # Shape: (week, harmonic, [sin, cos]).  The buffer is versioned in the
        # checkpoint and cannot be tuned with incidence independently of dates.
        self.register_buffer("calendar_basis", basis.detach().clone())
        self.register_buffer("calendar_harmonic_amplitudes", amplitudes.detach().clone())
        # Shape: (strain, harmonic, [sin, cos]); starts at zero, exactly reducing
        # M1 to the pre-existing weather-attention model at initialization.
        self.calendar_unconstrained = nn.Parameter(torch.zeros(3, 2, 2, dtype=basis.dtype))

    def bounded_calendar_coefficients(self):
        """Return per-strain harmonic vectors with norm bounded by the declared amplitudes."""
        raw = self.calendar_unconstrained
        amplitudes = self.calendar_harmonic_amplitudes.to(device=raw.device, dtype=raw.dtype).view(1, 2, 1)
        norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
        # A radial tanh map enforces a transparent maximum logit amplitude per
        # harmonic.  Its exact zero-limit is one, so a zero-initialized calendar
        # term stays equivalent to M0 *and* receives a non-zero first-order
        # gradient during training.
        eps = torch.finfo(raw.dtype).eps
        safe_scale = amplitudes * torch.tanh(norm / amplitudes) / torch.clamp(norm, min=eps)
        scale = torch.where(norm <= eps, torch.ones_like(safe_scale), safe_scale)
        return raw * scale

    def calendar_raw_logits(self):
        basis = self.calendar_basis
        coefficients = self.bounded_calendar_coefficients()
        return torch.einsum("thc,shc->ts", basis.reshape(basis.shape[0], 2, 2), coefficients)

    def calendar_metadata(self):
        return {
            "contract": self.calendar_baseline_contract,
            "basis": "annual_sin_cos_harmonics_1_and_2_from_observation_dates",
            "n_harmonics": 2,
            "harmonic_max_raw_logit_amplitudes": [
                float(value) for value in self.calendar_harmonic_amplitudes.detach().cpu().tolist()
            ],
            "calendar_is_separate_from_weather_attention": True,
            "weekly_free_time_forcing_allowed": False,
        }

    def forward(self, x_seq):
        weather_raw_logits, attention = super().forward(x_seq)
        if x_seq.ndim != 3 or x_seq.shape[0] != self.calendar_basis.shape[0]:
            raise ValueError(
                "calendar model requires the same complete T-week weather timeline used to construct calendar_basis"
            )
        calendar_logits = self.calendar_raw_logits().to(device=weather_raw_logits.device, dtype=weather_raw_logits.dtype)
        return weather_raw_logits + calendar_logits, attention
