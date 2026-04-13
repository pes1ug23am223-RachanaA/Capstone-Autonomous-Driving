"""
PPO Policy for flat YOLO observation vector.

Architecture:
  obs (31,)  →  YOLOFlatExtractor  →  features (128,)  →  PPO actor/critic heads

Phase 1: YOLO portion (indices 0:25) is all zeros (no NPCs). The extractor
         learns to rely on scalar state (indices 25:31) for locomotion.
Phase 2: Load phase 1 checkpoint, enable NPCs. YOLO portion fills with real
         detections. The policy adapts through continued training — the scalar
         locomotion pathway is already trained and transfers cleanly.

No architecture changes needed between phases. Same network, same obs dim.
"""

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces
from typing import Dict


class YOLOFlatExtractor(BaseFeaturesExtractor):
    """
    Two-layer MLP feature extractor for the flat 31-dim observation.

    Input  [0:25]: YOLO perception (zeros in phase 1, detections in phase 2)
    Input [25:31]: Scalar state (v, s, d, theta_err, kappa, d_goal)
    Output:        128-dim feature vector for PPO actor/critic heads
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        obs_dim = observation_space.shape[0]  # 31
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations.float())


def create_ppo_policy_kwargs(features_dim: int = 128) -> Dict:
    return {
        'features_extractor_class':  YOLOFlatExtractor,
        'features_extractor_kwargs': {'features_dim': features_dim},
        'net_arch': dict(pi=[256, 256], vf=[256, 256]),
        'activation_fn': nn.ReLU,
    }