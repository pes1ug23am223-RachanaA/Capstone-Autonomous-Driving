"""
Behavioural Cloning (BC) pretraining on expert autopilot demonstrations.

Loads the 850k PPO checkpoint, fine-tunes it on expert demos via supervised
learning, then saves the BC-warmed weights ready for PPO phase 2 resume.

Usage:
    python src/bc_pretrain.py \
        --model  models/ppo_yolo_20260220_204823/checkpoints/ppo_yolo_850000_steps \
        --demos  demos/expert_demos.npz \
        --config config/config.yaml \
        --epochs 30 \
        --lr     3e-5 \
        --output models/bc_warmed/bc_policy

After this, resume PPO phase 2 with:
    python src/train.py --config config/config.yaml \
        --resume models/bc_warmed/bc_policy

Key idea:
    BC loss = MSE(policy_mean_action, expert_action)
    We only update the ACTOR (policy head), not the value function.
    This preserves the critic's value estimates while shaping the actor
    toward expert behaviour.
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from environment import CARLAEnv
from agent.ppo_policy import create_ppo_policy_kwargs
from utils.helpers import load_config


def make_env(config, seed=999):
    def _init():
        env = CARLAEnv({**config, 'carla': {**config['carla']}})
        env.reset(seed=seed)
        return env
    return _init


def load_demos(demo_path: str, vecnorm: VecNormalize = None):
    """Load and optionally normalise demonstrations."""
    data = np.load(demo_path)
    obs     = data['observations'].astype(np.float32)   # (N, 31)
    actions = data['actions'].astype(np.float32)        # (N, 3)

    print(f"Loaded demos: {obs.shape[0]:,} pairs  "
          f"obs={obs.shape}  actions={actions.shape}")

    # Apply same VecNormalize transform the policy expects
    if vecnorm is not None:
        obs = vecnorm.normalize_obs(obs)
        print("Observations normalised using VecNormalize stats.")

    return torch.FloatTensor(obs), torch.FloatTensor(actions)


def bc_pretrain(model_path: str, demo_path: str, config_path: str,
                output_path: str, n_epochs: int = 30,
                lr: float = 3e-5, batch_size: int = 256,
                vecnorm_path: str = None):

    config = load_config(config_path)

    print(f"\n{'='*60}")
    print(f"BEHAVIOURAL CLONING PRETRAINING")
    print(f"{'='*60}")
    print(f"Base model  : {model_path}")
    print(f"Demos       : {demo_path}")
    print(f"Epochs      : {n_epochs}")
    print(f"LR          : {lr}")
    print(f"Batch size  : {batch_size}")
    print(f"Output      : {output_path}")
    print(f"{'='*60}\n")

    # ── Build env (needed to load PPO) ──────────────────────────────
    print("Creating environment for model loading ...")
    vec_env = DummyVecEnv([make_env(config, seed=999)])
    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    # ── Load VecNormalize stats ──────────────────────────────────────
    if vecnorm_path is None:
        # Auto-detect
        model_dir = Path(model_path).parent
        candidates = [
            model_dir / 'vec_normalize.pkl',
            model_dir / 'vec_normalize_interrupted.pkl',
            model_dir.parent / 'vec_normalize.pkl',
            model_dir.parent / 'vec_normalize_interrupted.pkl',
        ]
        for c in candidates:
            if c.exists():
                vecnorm_path = str(c)
                print(f"Auto-detected VecNormalize: {vecnorm_path}")
                break

    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training    = False
        vec_env.norm_reward = False
        print("VecNormalize stats loaded.")
    else:
        print("Warning: no VecNormalize found — obs not normalised.")
        vec_env = None

    # ── Load PPO model ───────────────────────────────────────────────
    print(f"\nLoading PPO model: {model_path}")
    model = PPO.load(model_path, env=vec_env, device='cpu')
    policy = model.policy
    policy.train()

    total_params = sum(p.numel() for p in policy.parameters())
    print(f"Policy loaded | params={total_params:,}")

    # ── Load demonstrations ──────────────────────────────────────────
    print(f"\nLoading demonstrations: {demo_path}")
    obs_tensor, action_tensor = load_demos(demo_path, vecnorm=vec_env)

    dataset    = TensorDataset(obs_tensor, action_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=True, drop_last=True)
    print(f"DataLoader: {len(dataset):,} samples, "
          f"{len(dataloader)} batches/epoch\n")

    # ── BC Training loop ─────────────────────────────────────────────
    # Only optimise actor parameters (mlp_extractor + action_net)
    # Leave value_net alone to preserve critic estimates
    actor_params = (
        list(policy.mlp_extractor.parameters()) +
        list(policy.action_net.parameters()) +
        list(policy.features_extractor.parameters())
    )
    optimizer = torch.optim.Adam(actor_params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 0.1
    )

    print(f"{'─'*60}")
    print(f"{'Epoch':>6}  {'BC Loss':>10}  {'Steer Loss':>11}  "
          f"{'Throttle':>10}  {'Brake':>8}  {'LR':>10}")
    print(f"{'─'*60}")

    best_loss    = float('inf')
    output_dir   = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(n_epochs):
        epoch_losses = []
        steer_losses, throttle_losses, brake_losses = [], [], []

        for obs_batch, action_batch in dataloader:
            optimizer.zero_grad()

            # Get policy's predicted action mean
            # policy.evaluate_actions returns values, log_prob, entropy
            # We need the distribution mean directly
            features      = policy.extract_features(obs_batch)
            latent_pi, _  = policy.mlp_extractor(features)
            mean_actions   = policy.action_net(latent_pi)

            # BC loss: MSE between policy mean and expert actions
            # Separate losses per action dimension for diagnostics
            steer_loss    = F.mse_loss(mean_actions[:, 0], action_batch[:, 0])
            throttle_loss = F.mse_loss(mean_actions[:, 1], action_batch[:, 1])
            brake_loss    = F.mse_loss(mean_actions[:, 2], action_batch[:, 2])

            # Weight steer more heavily — it's the most safety-critical
            loss = 6.0 * steer_loss + 2.0 * throttle_loss + brake_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, max_norm=0.5)
            optimizer.step()

            epoch_losses.append(loss.item())
            steer_losses.append(steer_loss.item())
            throttle_losses.append(throttle_loss.item())
            brake_losses.append(brake_loss.item())

        scheduler.step()

        mean_loss     = np.mean(epoch_losses)
        mean_steer    = np.mean(steer_losses)
        mean_throttle = np.mean(throttle_losses)
        mean_brake    = np.mean(brake_losses)
        current_lr    = optimizer.param_groups[0]['lr']

        print(f"  {epoch+1:4d}   {mean_loss:10.6f}   {mean_steer:11.6f}   "
              f"{mean_throttle:10.6f}   {mean_brake:8.6f}   {current_lr:10.2e}")

        # Save best model
        if mean_loss < best_loss:
            best_loss = mean_loss
            model.save(output_path + '_best')

    print(f"{'─'*60}")
    print(f"\nBest BC loss: {best_loss:.6f}")

    # ── Save final model ─────────────────────────────────────────────
    model.save(output_path)
    if vec_env is not None:
        # Re-enable training mode for PPO phase 2 resume
        vec_env.training = True
        vec_env.save(str(output_dir / 'vec_normalize.pkl'))
        print(f"VecNormalize saved: {output_dir / 'vec_normalize.pkl'}")

    print(f"\nBC-warmed model saved: {output_path}")
    print(f"Best checkpoint    : {output_path}_best")
    print(f"\nTo resume PPO phase 2 from BC-warmed model:")
    print(f"  python src/train.py --config config/config.yaml "
          f"--resume {output_path}")

    if vec_env is not None:
        vec_env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BC pretraining on expert demos')
    parser.add_argument('--model',   type=str, required=True,
                        help='Path to 850k PPO checkpoint (no .zip)')
    parser.add_argument('--demos',   type=str, default='demos/expert_demos.npz')
    parser.add_argument('--config',  type=str, default='config/config.yaml')
    parser.add_argument('--output',  type=str, default='models/bc_warmed/bc_policy',
                        help='Output path for BC-warmed model (no .zip)')
    parser.add_argument('--epochs',  type=int, default=30)
    parser.add_argument('--lr',      type=float, default=3e-5,
                        help='Learning rate — keep small to not destroy PPO weights')
    parser.add_argument('--batch',   type=int, default=256)
    parser.add_argument('--vecnorm', type=str, default=None,
                        help='Path to vec_normalize.pkl (auto-detected if not set)')
    args = parser.parse_args()

    bc_pretrain(
        model_path=args.model,
        demo_path=args.demos,
        config_path=args.config,
        output_path=args.output,
        n_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch,
        vecnorm_path=args.vecnorm
    )