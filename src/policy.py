"""Physics-informed Residual Deep Score MaskablePPO policy for 3-decision EMS control."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


def _zero_init_last_linear(seq: nn.Sequential) -> None:
    """Zero-initialize final linear layer so policy starts from exact physics priors."""
    last = seq[-1]
    if isinstance(last, nn.Linear):
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)


class DeepScoreExtractor(nn.Module):
    """Residual permutation-invariant zone/candidate/queue scorer for MaskableActorCriticPolicy."""

    def __init__(
        self,
        feature_dim: int,
        *,
        num_zones: int,
        k_nearest: int,
        q_candidates: int = 8,
        version: str = "B",
        hidden_dim: int = 64,
        num_zone_feats: int = 8,
        num_cand_feats: int = 6,
        num_queue_feats: int = 5,
        num_global_feats: int = 7,
    ) -> None:
        super().__init__()
        expected_dim = (
            num_zone_feats * num_zones
            + num_cand_feats * k_nearest
            + num_queue_feats * q_candidates
            + num_global_feats
        )
        if feature_dim != expected_dim:
            raise ValueError(
                f"Expected feature_dim={expected_dim} for Z={num_zones}, K={k_nearest}, Q={q_candidates}, got {feature_dim}"
            )
        if version not in ("A", "B"):
            raise ValueError(f"version must be 'A' or 'B', got {version!r}")

        self.num_zones = int(num_zones)
        self.k_nearest = int(k_nearest)
        self.q_candidates = int(q_candidates)
        self.version = version
        self.hidden_dim = int(hidden_dim)
        self.num_zone_feats = int(num_zone_feats)
        self.num_cand_feats = int(num_cand_feats)
        self.num_queue_feats = int(num_queue_feats)
        self.num_global_feats = int(num_global_feats)

        self.latent_dim_pi = (
            self.k_nearest if self.version == "A" else self.k_nearest + self.num_zones + self.q_candidates
        )
        self.latent_dim_vf = self.hidden_dim

        self.zone_encoder = nn.Sequential(
            nn.Linear(self.num_zone_feats, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        global_ctx_dim = 2 * self.hidden_dim + self.num_global_feats

        # Learnable physics-prior weights + bounded neural residuals
        self.disp_travel_w = nn.Parameter(torch.tensor(12.0))
        self.disp_sla_w = nn.Parameter(torch.tensor(4.0))
        self.disp_loss_w = nn.Parameter(torch.tensor(1.5))
        self.dispatch_scorer = nn.Sequential(
            nn.Linear(self.num_cand_feats + global_ctx_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        _zero_init_last_linear(self.dispatch_scorer)

        self.reposition_scorer: nn.Sequential | None = None
        self.queue_scorer: nn.Sequential | None = None
        if self.version == "B":
            self.repo_gain_w = nn.Parameter(torch.tensor(10.0))
            self.repo_travel_w = nn.Parameter(torch.tensor(3.0))
            self.reposition_scorer = nn.Sequential(
                nn.Linear(self.hidden_dim + self.num_zone_feats + global_ctx_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            _zero_init_last_linear(self.reposition_scorer)

            self.queue_travel_w = nn.Parameter(torch.tensor(10.0))
            self.queue_wait_w = nn.Parameter(torch.tensor(1.0))
            self.queue_scorer = nn.Sequential(
                nn.Linear(self.num_queue_feats + global_ctx_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            _zero_init_last_linear(self.queue_scorer)

        self.critic_net = nn.Sequential(
            nn.Linear(global_ctx_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )

    def _encode(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = features.shape[0]
        z_end = self.num_zone_feats * self.num_zones
        c_end = z_end + self.num_cand_feats * self.k_nearest
        q_end = c_end + self.num_queue_feats * self.q_candidates

        zone_feats = features[:, :z_end].reshape(bsz, self.num_zones, self.num_zone_feats)
        cand_feats = features[:, z_end:c_end].reshape(bsz, self.k_nearest, self.num_cand_feats)
        queue_feats = features[:, c_end:q_end].reshape(bsz, self.q_candidates, self.num_queue_feats)
        global_feats = features[:, q_end:]

        zone_emb = self.zone_encoder(zone_feats)
        pool_mean = zone_emb.mean(dim=1)
        pool_max = zone_emb.max(dim=1).values
        global_ctx = torch.cat([pool_mean, pool_max, global_feats], dim=-1)
        return zone_feats, zone_emb, cand_feats, queue_feats, global_feats, global_ctx

    def _compute_actor_logits(
        self,
        zone_feats: torch.Tensor,
        zone_emb: torch.Tensor,
        cand_feats: torch.Tensor,
        queue_feats: torch.Tensor,
        global_feats: torch.Tensor,
        global_ctx: torch.Tensor,
    ) -> torch.Tensor:
        bsz = zone_feats.shape[0]
        is_crit = global_feats[:, 3].unsqueeze(1)

        disp_prior = (
            -self.disp_travel_w * cand_feats[..., 0]
            + self.disp_sla_w * is_crit * cand_feats[..., 4]
            - self.disp_loss_w * (1.0 - is_crit) * cand_feats[..., 5]
        )
        g_cand = global_ctx.unsqueeze(1).expand(bsz, self.k_nearest, -1)
        disp_res = 2.0 * torch.tanh(self.dispatch_scorer(torch.cat([cand_feats, g_cand], dim=-1)).squeeze(-1))
        disp_logits = disp_prior + disp_res

        if self.version == "A" or self.reposition_scorer is None or self.queue_scorer is None:
            return disp_logits

        repo_prior = self.repo_gain_w * zone_feats[..., 7] - self.repo_travel_w * zone_feats[..., 6] * (
            1.0 - zone_feats[..., 3]
        )
        g_zone = global_ctx.unsqueeze(1).expand(bsz, self.num_zones, -1)
        repo_res = 2.0 * torch.tanh(
            self.reposition_scorer(torch.cat([zone_emb, zone_feats, g_zone], dim=-1)).squeeze(-1)
        )
        repo_logits = repo_prior + repo_res

        queue_prior = -self.queue_travel_w * queue_feats[..., 0] + self.queue_wait_w * queue_feats[..., 1]
        g_queue = global_ctx.unsqueeze(1).expand(bsz, self.q_candidates, -1)
        queue_res = 2.0 * torch.tanh(self.queue_scorer(torch.cat([queue_feats, g_queue], dim=-1)).squeeze(-1))
        queue_logits = queue_prior + queue_res

        return torch.cat([disp_logits, repo_logits, queue_logits], dim=-1)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        """Compute unmasked logits [B, K] (Version A) or [B, K + Z + Q] (Version B)."""
        zone_feats, zone_emb, cand_feats, queue_feats, global_feats, global_ctx = self._encode(features)
        return self._compute_actor_logits(zone_feats, zone_emb, cand_feats, queue_feats, global_feats, global_ctx)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        """Compute critic latent [B, hidden_dim]."""
        _, _, _, _, _, global_ctx = self._encode(features)
        return self.critic_net(global_ctx)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute both actor logits and critic latent in a single shared encoding pass."""
        zone_feats, zone_emb, cand_feats, queue_feats, global_feats, global_ctx = self._encode(features)
        latent_pi = self._compute_actor_logits(
            zone_feats, zone_emb, cand_feats, queue_feats, global_feats, global_ctx
        )
        latent_vf = self.critic_net(global_ctx)
        return latent_pi, latent_vf

    def actor_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters contributing to actor logits (for BC warm-start)."""
        params: list[nn.Parameter] = (
            list(self.zone_encoder.parameters())
            + list(self.dispatch_scorer.parameters())
            + [self.disp_travel_w, self.disp_sla_w, self.disp_loss_w]
        )
        if self.reposition_scorer is not None:
            params += list(self.reposition_scorer.parameters()) + [self.repo_gain_w, self.repo_travel_w]
        if self.queue_scorer is not None:
            params += list(self.queue_scorer.parameters()) + [self.queue_travel_w, self.queue_wait_w]
        return params


class DeepScoreMaskablePolicy(MaskableActorCriticPolicy):
    """Custom MaskableActorCriticPolicy backed by Residual DeepScoreExtractor."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Any,
        *args: Any,
        num_zones: int = 40,
        k_nearest: int = 5,
        q_candidates: int = 8,
        version: str = "B",
        hidden_dim: int = 64,
        **kwargs: Any,
    ) -> None:
        self.num_zones = int(num_zones)
        self.k_nearest = int(k_nearest)
        self.q_candidates = int(q_candidates)
        self.version = str(version)
        self.hidden_dim = int(hidden_dim)
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = DeepScoreExtractor(
            self.features_dim,
            num_zones=self.num_zones,
            k_nearest=self.k_nearest,
            q_candidates=self.q_candidates,
            version=self.version,
            hidden_dim=self.hidden_dim,
        )

    def _build(self, lr_schedule: Any) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )
