"""Residual temporal encoders and multi-window fusion decoders."""
from __future__ import annotations

import torch
from torch import nn


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 1),
        )
        self.activation = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.activation(values + self.block(values))


class TemporalConvEncoder(nn.Module):
    """Map [batch, electrode, time] ECoG to one word-level embedding."""

    def __init__(
        self,
        n_channels: int,
        output_dim: int,
        hidden_dim: int = 128,
        depth: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv1d(n_channels, hidden_dim, 1),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
        )
        self.temporal = nn.Sequential(
            *[
                ResidualTemporalBlock(hidden_dim, dilation=2**index, dropout=dropout)
                for index in range(depth)
            ]
        )
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, ecog: torch.Tensor) -> torch.Tensor:
        hidden = self.temporal(self.spatial(ecog))
        return self.projection(hidden.mean(dim=-1))


class MultiWindowTemporalEncoder(nn.Module):
    """Fuse genuinely different word-locked ECoG windows.

    Input has shape ``[batch, window, shared_component, time]``.  A shared
    encoder is deliberately used for all windows: the comparison should test
    the information supplied by different temporal extents, rather than give
    every extent an unrelated high-capacity network.  A sample-dependent gate
    then decides how much each window contributes to the decoded embedding.
    """

    def __init__(
        self,
        n_channels: int,
        output_dim: int,
        n_windows: int = 3,
        hidden_dim: int = 96,
        depth: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_windows = n_windows
        self.encoder = TemporalConvEncoder(
            n_channels=n_channels,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            depth=depth,
            dropout=dropout,
        )
        self.window_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(n_windows)]
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * n_windows, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_windows),
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self, ecog: torch.Tensor, return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if ecog.ndim != 4 or ecog.shape[1] != self.n_windows:
            raise ValueError(
                f"expected [batch, {self.n_windows}, channel, time], got "
                f"{tuple(ecog.shape)}"
            )
        representations = torch.stack(
            [
                self.window_norms[index](self.encoder(ecog[:, index]))
                for index in range(self.n_windows)
            ],
            dim=1,
        )
        logits = self.fusion_gate(representations.flatten(start_dim=1))
        weights = torch.softmax(logits, dim=1)
        fused = torch.sum(representations * weights.unsqueeze(-1), dim=1)
        prediction = self.output(fused)
        if return_details:
            return prediction, {
                "window_weights": weights,
                "window_representations": representations,
            }
        return prediction


class MultiScaleFusionDecoder(nn.Module):
    """Multi-scale temporal fusion decoder of TADA.

    Window representations from one shared temporal encoder are concatenated
    and decoded by ``num_experts`` linear experts. Expert weights are
    ``normalize(top_k(softmax(router(h + W r)) * softmax(g + V r)))``, where
    ``r`` is a per-scale, label-free alignment-reliability descriptor of the participant
    (see ``multiwindow_srm.alignment_reliability``) and ``g`` a learnable expert prior.
    ``r`` is available for unseen participants; ``r = 0`` represents the
    average source participant.

    The gated expert mixture builds on MIND (Yin et al., ICASSP 2026), with its
    participant-ID terms replaced by the reliability descriptor.
    """

    def __init__(
        self,
        n_channels: int,
        output_dim: int,
        n_windows: int = 3,
        hidden_dim: int = 96,
        depth: int = 3,
        dropout: float = 0.2,
        num_experts: int = 6,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.n_windows = n_windows
        self.num_experts = num_experts
        self.top_k = top_k
        self.encoder = TemporalConvEncoder(
            n_channels=n_channels, output_dim=hidden_dim,
            hidden_dim=hidden_dim, depth=depth, dropout=dropout,
        )
        self.window_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(n_windows)]
        )
        fused_dim = hidden_dim * n_windows
        # Module creation order fixes the seeded initialization; keep it.
        self.router = nn.Linear(fused_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Dropout(dropout), nn.Linear(fused_dim, output_dim))
            for _ in range(num_experts)
        ])
        self.expert_logit = nn.Parameter(torch.zeros(num_experts))
        self.reliability_prior = nn.Linear(n_windows, num_experts)
        self.reliability_router = nn.Linear(n_windows, fused_dim)
        for layer in (self.reliability_prior, self.reliability_router):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Set by fit_decoder / set_active_subject for evaluation.
        self.reliability_table: dict[str, torch.Tensor] | None = None
        self.active_subject: str | None = None
        self.load_balance_loss: torch.Tensor | None = None

    def _reliability(self, reliability, batch: int, device) -> torch.Tensor:
        if reliability is not None:
            return reliability
        if self.reliability_table is None or self.active_subject is None:
            raise RuntimeError(
                "pass reliability or call set_active_subject before decoding"
            )
        return self.reliability_table[self.active_subject].to(device).expand(batch, -1)

    def forward(
        self, ecog: torch.Tensor, reliability: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if ecog.ndim != 4 or ecog.shape[1] != self.n_windows:
            raise ValueError(
                f"expected [batch, {self.n_windows}, channel, time], got {tuple(ecog.shape)}"
            )
        fused = torch.cat([
            self.window_norms[index](self.encoder(ecog[:, index]))
            for index in range(self.n_windows)
        ], dim=1)
        reliability = self._reliability(reliability, len(fused), fused.device)
        router_probs = torch.softmax(
            self.router(fused + self.reliability_router(reliability)), dim=-1
        )
        prior = torch.softmax(
            self.expert_logit.unsqueeze(0) + self.reliability_prior(reliability), dim=-1
        )
        values, index = torch.topk(router_probs * prior, self.top_k, dim=-1)
        weights = torch.zeros_like(router_probs).scatter(-1, index, values)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        expert_out = torch.stack([expert(fused) for expert in self.experts], dim=1)
        prediction = torch.sum(expert_out * weights.unsqueeze(-1), dim=1)
        # Balance the dense router probabilities across experts.
        importance = router_probs.mean(dim=0)
        self.load_balance_loss = self.num_experts * torch.sum(importance * importance)
        if return_details:
            return prediction, {"expert_weights": weights, "router_probs": router_probs}
        return prediction
