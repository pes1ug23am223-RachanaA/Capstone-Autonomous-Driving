"""
bev_policy.py
-------------
Stable-Baselines 3 - compatible Actor-Critic policy that processes a Dict
observation space containing:
  'bev'    – (64, 64) float32 Bird's Eye View occupancy grid
  'scalar' – (6,)     float32 normalised ego-state vector

Architecture
------------
BEV grid (1 × 64 × 64)  → CNN branch
  Conv2d(1,  32, 3, pad=1) → ReLU
  Conv2d(32, 64, 3, pad=1) → ReLU
  MaxPool2d(2)                          # → 32 × 32
  Conv2d(64, 64, 3, pad=1) → ReLU
  MaxPool2d(2)                          # → 16 × 16
  Flatten  (64 × 16 × 16 = 16384)
  Linear(16384, 256)       → ReLU
  Linear(256,   128)       → ReLU
  ─────────────────────────────────  128-dim spatial features

Scalar (6-dim) → MLP branch
  Linear(6,  64) → ReLU
  Linear(64, 32) → ReLU
  ─────────────────────────────────  32-dim motion features

Concat → 160-dim
  [fed into SB3 mlp_extractor with net_arch=[dict(pi=[128,64], vf=[128,64])]]
  → action head  (steer, throttle, brake)
  → value  head

Usage
-----
  from bev_policy import BEVPolicy
  model = PPO(BEVPolicy, env, verbose=1)
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


# ===========================================================================
class BEVFeaturesExtractor(BaseFeaturesExtractor):
    """Dual-branch feature extractor for BEV + scalar observations."""

    # Total output dimension = 128 (CNN) + 32 (MLP) = 160
    _FEATURES_DIM = 160

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = _FEATURES_DIM,
    ) -> None:
        super().__init__(observation_space, features_dim)

        # ── CNN branch  (BEV grid: 1 × 64 × 64) ─────────────────────
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 64×64 → 32×32
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 32×32 → 16×16
            nn.Flatten(),                        # 64 × 16 × 16 = 16 384
            nn.Linear(64 * 16 * 16, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # ── MLP branch  (scalar state: 6-dim) ────────────────────────
        self.mlp_branch = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

    # ------------------------------------------------------------------
    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        bev    = observations["bev"]     # (B, 64, 64)
        scalar = observations["scalar"]  # (B, 6)

        # BEV needs a channel dimension for the CNN
        bev = bev.unsqueeze(1).float()   # (B, 1, 64, 64)
        scalar = scalar.float()

        spatial = self.cnn_branch(bev)   # (B, 128)
        motion  = self.mlp_branch(scalar)# (B, 32)

        return torch.cat([spatial, motion], dim=1)  # (B, 160)


# ===========================================================================
class BEVPolicy(MultiInputActorCriticPolicy):
    """SB3 PPO policy that uses the BEV CNN + scalar MLP feature extractor.

    The net_arch adds two shared hidden layers (128→64) after the feature
    extractor before separate pi / vf heads, matching the specification:
        160 → 128 → 64 → [pi_head | vf_head]
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Inject defaults before passing to parent __init__
        kwargs.setdefault("features_extractor_class", BEVFeaturesExtractor)
        kwargs.setdefault("features_extractor_kwargs", {"features_dim": 160})
        # net_arch: shared layers for both pi and vf
        kwargs.setdefault("net_arch", [dict(pi=[128, 64], vf=[128, 64])])
        super().__init__(*args, **kwargs)
