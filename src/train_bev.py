"""
train.py
--------
Three-phase training pipeline:

  Phase 1 – Behavioural Cloning (BC)
      Collect expert demonstrations (rule-based or joystick teleoperation).
      Supervised: loss = MSE(π(obs), a_expert).  No traffic, fixed route.

  Phase 2 – PPO fine-tuning, no traffic
      Warm-start policy from BC checkpoint.
      n_vehicles = 0, energy penalty active.

  Phase 3 – PPO fine-tuning, traffic + domain randomisation
      Resume from Phase 2.
      n_vehicles = 5–10, weather / lighting / NPC density randomised per episode.

Usage
-----
  # Phase 1 – collect demos then run BC
  python train.py --phase 1 --config ../config/config.yaml

  # Phase 2 – RL, no traffic
  python train.py --phase 2 --config ../config/config.yaml \
                  --bc-checkpoint checkpoints/bc_policy.zip

  # Phase 3 – RL, traffic + domain randomisation
  python train.py --phase 3 --config ../config/config.yaml \
                  --checkpoint checkpoints/phase2_final.zip \
                  --n-vehicles 8
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# ── SB3 imports ────────────────────────────────────────────────────────────
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.logger import configure as sb3_configure
from stable_baselines3.common.utils import set_random_seed

# ── Project imports (flat src/) ────────────────────────────────────────────
_SRC = Path(__file__).parent
sys.path.insert(0, str(_SRC))

from bev_policy import BEVPolicy
from carla_env_bev  import CarlaEnv


# ===========================================================================
# Argument parsing
# ===========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARLA BEV PPO Training")
    p.add_argument(
        "--phase",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Training phase (1=BC, 2=PPO no-traffic, 3=PPO with traffic)",
    )
    p.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parents[1] / "config" / "config.yaml"),
        help="Path to config.yaml",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to existing SB3 .zip checkpoint to resume from",
    )
    p.add_argument(
        "--bc-checkpoint",
        type=str,
        default=None,
        help="Path to BC policy checkpoint to warm-start Phase 2",
    )
    p.add_argument(
        "--n-vehicles",
        type=int,
        default=None,
        help="Override traffic n_vehicles from config",
    )
    p.add_argument(
        "--demo-dir",
        type=str,
        default="demos",
        help="Directory to save/load BC demonstration data",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints",
    )
    p.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Tensorboard / SB3 log directory",
    )
    p.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total_timesteps from config",
    )
    return p.parse_args()


# ===========================================================================
# Expert / Rule-based controller (used for BC demo collection)
# ===========================================================================
class SimplePIDExpert:
    """Rule-based expert that follows the route using PID-like control.

    Uses HD-map state (v, d, theta_err) from the scalar observation to
    generate [steer, throttle, brake] actions that imitate a human driver.
    """

    def __init__(
        self,
        target_speed: float = 8.0,    # m/s
        kp_steer: float     = 1.2,
        kd_steer: float     = 0.2,
        kp_speed: float     = 0.5,
    ) -> None:
        self.target_speed = target_speed
        self.kp_steer     = kp_steer
        self.kd_steer     = kd_steer
        self.kp_speed     = kp_speed
        self._prev_theta  = 0.0

    def predict(self, scalar_obs: np.ndarray) -> np.ndarray:
        """
        Args:
            scalar_obs: length-6 vector
              [v/30, s/1000, d/5, theta/π, kappa×10, d_goal/1000]

        Returns:
            action: [steer, throttle, brake] as float32 array.
        """
        v         = scalar_obs[0] * 30.0
        d         = scalar_obs[2] * 5.0
        theta_err = scalar_obs[3] * math.pi

        # Steering: proportional to heading error + lateral deviation correction
        steer_raw = self.kp_steer * theta_err + 0.3 * d
        steer = float(np.clip(steer_raw, -0.3, 0.3))

        # Speed control
        speed_err = self.target_speed - v
        throttle  = float(np.clip(self.kp_speed * speed_err, 0.0, 1.0))
        brake     = float(np.clip(-self.kp_speed * speed_err, 0.0, 0.3))

        return np.array([steer, throttle, brake], dtype=np.float32)


# ===========================================================================
# Phase 1 – Behavioural Cloning
# ===========================================================================
def run_bc_phase(
    cfg: dict,
    env: CarlaEnv,
    demo_dir: str,
    output_dir: str,
    n_demos: int = 50_000,
) -> PPO:
    """Collect expert demonstrations and train BC policy.

    Returns the warm-started SB3 PPO model (weights frozen to BC solution).
    """
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from stable_baselines3.common.utils import obs_as_tensor

    os.makedirs(demo_dir,   exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    demo_file = os.path.join(demo_dir, "demos.npz")

    # ── Collect demos if not already on disk ──────────────────────────
    if not os.path.exists(demo_file):
        print(f"[BC] Collecting {n_demos} expert demonstrations …")
        expert = SimplePIDExpert(target_speed=cfg["safety"]["target_speed"] * 0.7)

        bev_list:    list[np.ndarray] = []
        scalar_list: list[np.ndarray] = []
        action_list: list[np.ndarray] = []

        obs, _ = env.reset()
        for step in range(n_demos):
            action = expert.predict(obs["scalar"])
            bev_list.append(obs["bev"].copy())
            scalar_list.append(obs["scalar"].copy())
            action_list.append(action)

            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()

            if (step + 1) % 5000 == 0:
                print(f"  collected {step + 1}/{n_demos} demos")

        np.savez(
            demo_file,
            bev=np.stack(bev_list),
            scalar=np.stack(scalar_list),
            actions=np.stack(action_list),
        )
        print(f"[BC] Saved {n_demos} demos to {demo_file}")

    # ── Load demos ────────────────────────────────────────────────────
    data = np.load(demo_file)
    bev_t    = torch.as_tensor(data["bev"],    dtype=torch.float32)
    scalar_t = torch.as_tensor(data["scalar"], dtype=torch.float32)
    action_t = torch.as_tensor(data["actions"],dtype=torch.float32)

    dataset    = TensorDataset(bev_t, scalar_t, action_t)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0)

    # ── Build policy (via PPO so we get the full SB3 wrapper) ─────────
    ppo_cfg = cfg["ppo"]
    model = PPO(
        BEVPolicy,
        env,
        learning_rate  = ppo_cfg["learning_rate"],
        n_steps        = ppo_cfg["n_steps"],
        batch_size     = ppo_cfg["batch_size"],
        n_epochs       = ppo_cfg["n_epochs"],
        gamma          = ppo_cfg["gamma"],
        gae_lambda     = ppo_cfg["gae_lambda"],
        clip_range     = ppo_cfg["clip_range"],
        ent_coef       = ppo_cfg["ent_coef"],
        verbose        = 1,
        seed           = cfg["training"]["seed"],
        device         = "auto",
    )
    policy_net = model.policy

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=3e-4)
    mse       = nn.MSELoss()
    device    = next(policy_net.parameters()).device

    print("[BC] Training to imitate expert …")
    for epoch in range(10):
        total_loss = 0.0
        for bev_b, sc_b, act_b in dataloader:
            bev_b = bev_b.to(device)
            sc_b  = sc_b.to(device)
            act_b = act_b.to(device)

            obs_dict = {"bev": bev_b, "scalar": sc_b}
            # Get deterministic action from policy
            actions, _, _ = policy_net(obs_dict, deterministic=True)
            loss = mse(actions, act_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(dataloader)
        print(f"  Epoch {epoch + 1:02d}/10  loss={avg:.5f}")

    ckpt_path = os.path.join(output_dir, "bc_policy.zip")
    model.save(ckpt_path)
    print(f"[BC] Saved policy → {ckpt_path}")
    return model


# ===========================================================================
# Phase 2 & 3 – PPO Fine-tuning
# ===========================================================================
def run_ppo_phase(
    cfg: dict,
    env: CarlaEnv,
    phase: int,
    checkpoint: str | None,
    output_dir: str,
    log_dir: str,
    total_timesteps: int,
) -> PPO:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir,    exist_ok=True)

    ppo_cfg = cfg["ppo"]

    if checkpoint and os.path.exists(checkpoint):
        print(f"[Phase {phase}] Loading checkpoint: {checkpoint}")
        model = PPO.load(checkpoint, env=env, device="auto")
        model.set_env(env)
    else:
        print(f"[Phase {phase}] Training from scratch …")
        model = PPO(
            BEVPolicy,
            env,
            learning_rate  = ppo_cfg["learning_rate"],
            n_steps        = ppo_cfg["n_steps"],
            batch_size     = ppo_cfg["batch_size"],
            n_epochs       = ppo_cfg["n_epochs"],
            gamma          = ppo_cfg["gamma"],
            gae_lambda     = ppo_cfg["gae_lambda"],
            clip_range     = ppo_cfg["clip_range"],
            ent_coef       = ppo_cfg["ent_coef"],
            verbose        = 1,
            seed           = cfg["training"]["seed"],
            device         = "auto",
        )

    # Logging
    sb3_logger = sb3_configure(
        os.path.join(log_dir, f"phase{phase}"),
        ["stdout", "tensorboard"],
    )
    model.set_logger(sb3_logger)

    # Callbacks
    save_freq = cfg["training"]["save_freq"]
    ckpt_cb = CheckpointCallback(
        save_freq=save_freq,
        save_path=output_dir,
        name_prefix=f"phase{phase}_ckpt",
    )

    print(f"[Phase {phase}] Training for {total_timesteps:,} timesteps …")
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList([ckpt_cb]),
        log_interval=cfg["training"]["log_interval"],
        reset_num_timesteps=(checkpoint is None),
    )

    final_path = os.path.join(output_dir, f"phase{phase}_final.zip")
    model.save(final_path)
    print(f"[Phase {phase}] Saved final model → {final_path}")
    return model


# ===========================================================================
# Entry point
# ===========================================================================
def main() -> None:
    args = parse_args()

    with open(args.config, "r") as fh:
        cfg = yaml.safe_load(fh)

    # Apply CLI overrides
    if args.n_vehicles is not None:
        cfg["traffic"]["n_vehicles"] = args.n_vehicles
    if args.total_timesteps is not None:
        cfg["training"]["total_timesteps"] = args.total_timesteps

    # Seeding
    seed = cfg["training"]["seed"]
    set_random_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir,    exist_ok=True)

    # ── Phase 1 : Behavioural Cloning ─────────────────────────────────
    if args.phase == 1:
        env   = CarlaEnv(config_path=args.config, training_phase=1)
        model = run_bc_phase(
            cfg        = cfg,
            env        = env,
            demo_dir   = args.demo_dir,
            output_dir = args.output_dir,
            n_demos    = 50_000,
        )
        env.close()

    # ── Phase 2 : PPO, no traffic ──────────────────────────────────────
    elif args.phase == 2:
        cfg["traffic"]["n_vehicles"] = 0

        env = CarlaEnv(config_path=args.config, training_phase=2)

        checkpoint = args.checkpoint or args.bc_checkpoint
        model = run_ppo_phase(
            cfg             = cfg,
            env             = env,
            phase           = 2,
            checkpoint      = checkpoint,
            output_dir      = args.output_dir,
            log_dir         = args.log_dir,
            total_timesteps = cfg["training"]["total_timesteps"],
        )
        env.close()

    # ── Phase 3 : PPO, traffic + domain randomisation ─────────────────
    elif args.phase == 3:
        if cfg["traffic"]["n_vehicles"] == 0:
            cfg["traffic"]["n_vehicles"] = 8   # default for phase 3

        env = CarlaEnv(config_path=args.config, training_phase=3)

        checkpoint = args.checkpoint
        if checkpoint is None:
            # Try to find phase 2 final automatically
            candidate = os.path.join(args.output_dir, "phase2_final.zip")
            if os.path.exists(candidate):
                checkpoint = candidate
                print(f"[Phase 3] Auto-detected phase-2 checkpoint: {checkpoint}")

        model = run_ppo_phase(
            cfg             = cfg,
            env             = env,
            phase           = 3,
            checkpoint      = checkpoint,
            output_dir      = args.output_dir,
            log_dir         = args.log_dir,
            total_timesteps = cfg["training"]["total_timesteps"],
        )
        env.close()

    else:
        print(f"Unknown phase: {args.phase}")
        sys.exit(1)

    print("Done.")


if __name__ == "__main__":
    main()
