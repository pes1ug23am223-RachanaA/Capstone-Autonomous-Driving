"""
Train PPO Agent for Autonomous Driving in CARLA
Phase 1: scalar state only (no traffic, YOLO outputs zeros)
Phase 2: resume from phase 1 checkpoint with n_vehicles > 0
"""

import sys
import os
from pathlib import Path
import argparse
from datetime import datetime
from typing import Dict
import carla

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from environment import CARLAEnv
from agent.ppo_policy import create_ppo_policy_kwargs
from utils.helpers import (load_config, save_config, setup_directories, set_seed,
                            RewardLogger, EpisodeTracker, print_config_summary)


class TrainingCallback(CheckpointCallback):

    def __init__(self, *args, reward_logger: RewardLogger = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_logger = reward_logger or RewardLogger()
        self.episode_count = 0

    # def _on_step(self) -> bool:
    #     buf = self.model.ep_info_buffer
    #     if len(buf) > self.episode_count:
    #         self.episode_count = len(buf)
    #         last_ep = buf[-1]
    #         self.reward_logger.log_episode(
    #             length=last_ep.get('l', 0),
    #             total_return=last_ep.get('r', 0),
    #             success=last_ep.get('term_reason') == 'goal_reached'
    #         )
    #         if self.episode_count % 10 == 0:
    #             summary = self.reward_logger.get_summary(window=10)
    #             print(f"\n[Episode {self.episode_count}]  "
    #                   f"mean_return={summary.get('mean_return', 0):.1f}  "
    #                   f"success={summary.get('success_rate', 0) * 100:.0f}%  "
    #                   f"mean_len={summary.get('mean_length', 0):.0f}")
    #     return super()._on_step()
    def _on_step(self) -> bool:
        buf = self.model.ep_info_buffer
        if len(buf) > self.episode_count:
            self.episode_count = len(buf)
            last_ep = buf[-1]
            self.reward_logger.log_episode(
                length=last_ep.get('l', 0),
                total_return=last_ep.get('r', 0),
                success=last_ep.get('term_reason') == 'goal_reached'
            )
            if self.episode_count % 10 == 0:
                summary = self.reward_logger.get_summary(window=10)
                print(f"\n[Episode {self.episode_count}]  "
                      f"mean_return={summary.get('mean_return', 0):.1f}  "
                      f"success={summary.get('success_rate', 0) * 100:.0f}%  "
                      f"mean_len={summary.get('mean_length', 0):.0f}")

        result = super()._on_step()

        # Save vecnorm alongside every checkpoint
        if self.n_calls % self.save_freq == 0:
            env = self.training_env
            if isinstance(env, VecNormalize):
                vecnorm_path = Path(self.save_path) / f'vec_normalize_{self.num_timesteps}_steps.pkl'
                env.save(str(vecnorm_path))

        return result

def make_env(config: Dict, rank: int = 0, seed: int = 0):
    """
    Return a zero-argument factory callable for DummyVecEnv.
    NOTE: No Monitor wrapper here — VecMonitor handles it at the vec level.
    """
    def _init():
        env_config = {**config, 'carla': {**config['carla']}}
        env_config['carla']['port'] = config['carla']['port'] + rank
        env = CARLAEnv(env_config)
        env.reset(seed=seed + rank)
        return env

    return _init


def run_spawn_sanity_check(env: CARLAEnv):
    """
    Reuses the already-constructed training env (rank 0, unwrapped).
    Resets it, then runs 10 steps at throttle=0.4 to verify:
      - theta_err is small at spawn
      - ds > 0 (vehicle moves forward)
      - velocity increases
    """
    import math

    print("\n" + "=" * 60)
    print("SPAWN SANITY CHECK")
    print("=" * 60)

    obs, _ = env.reset()
    # # --- PHYSICS DIAGNOSTIC ---
    # print("  Physics diagnostic: 30 raw ticks at throttle=1.0")
    # for i in range(30):
    #     env.vehicle.apply_control(carla.VehicleControl(
    #         throttle=1.0, steer=0.0, brake=0.0,
    #         hand_brake=False, manual_gear_shift=False
    #     ))
    #     env.world.tick()
    #     v = env.vehicle.get_velocity()
    #     speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)
    #     ctrl  = env.vehicle.get_control()
    #     print(f"    tick {i+1:02d}: speed={speed:.4f} m/s  gear={ctrl.gear}  "
    #         f"throttle={ctrl.throttle:.2f}  hand_brake={ctrl.hand_brake}")
    # # --- END DIAGNOSTIC ---
    print(f"  theta_err at spawn : {math.degrees(env.current_theta_err):.1f}°  (target < 20°)")
    print(f"  velocity at spawn  : {env.current_velocity:.3f} m/s")
    print(f"  s at spawn         : {env.current_s:.3f} m")
    print()

    all_ds_positive = True
    for i in range(10):
        obs, r, term, trunc, info = env.step(np.array([0.0, 0.4, 0.0], dtype=np.float32))
        ds = info.get('ds', 0.0)
        if ds < -0.01:          # small negatives are Frenet noise; flag real backward motion
            all_ds_positive = False
        print(f"  step {i+1:02d}: "
              f"ds={ds:+.4f}  "
              f"v={env.current_velocity:.3f} m/s  "
              f"theta_err={math.degrees(env.current_theta_err):.1f}°  "
              f"r={r:.3f}  "
              f"term={term}")
        if term or trunc:
            print("  Episode ended early during sanity check.")
            break

    print()
    if all_ds_positive:
        print("  PASS: vehicle moves forward on every step.")
    else:
        print("  WARNING: ds < 0 detected — check spawn yaw or hand-brake release.")

    print("=" * 60 + "\n")


def train(config_path: str, resume: str = None, sanity_check: bool = False):

    print("\n" + "=" * 60)
    print("HARDWARE")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU:     {torch.cuda.get_device_name(0)}")
    device = 'cpu'   # SB3 policy runs on CPU; YOLO uses its own device setting
    print("=" * 60 + "\n")

    config = load_config(config_path)
    print_config_summary(config)

    paths    = setup_directories(config)
    set_seed(config['training']['seed'])

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name  = f"ppo_yolo_{timestamp}"
    run_dir   = paths['models_dir'] / run_name
    run_dir.mkdir(exist_ok=True)
    save_config(config, str(run_dir / 'config.yaml'))

    print("Initializing CARLA environment ...")
    n_envs  = config['training'].get('n_envs', 1)
    env_fns = [make_env(config, rank=i, seed=config['training']['seed'])
               for i in range(n_envs)]

    vec_env = DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_reward=10.0)
    print(f"  {n_envs} environment(s) created.")

    # Sanity check: temporarily unwrap env 0 and run a quick episode
    if sanity_check:
        raw_env = vec_env.venv.envs[0]   # unwrapped CARLAEnv
        run_spawn_sanity_check(raw_env)
        raw_env.reset()                   # leave env in clean state for training

    print("Creating PPO agent ...")
    policy_kwargs = create_ppo_policy_kwargs(features_dim=128)

    # if resume:
    #     print(f"Resuming from: {resume}")
    #     model = PPO.load(resume, env=vec_env, device=device)
    if resume:
        print(f"Resuming from: {resume}")
        resume_dir = Path(resume).parent
        vecnorm_candidates = [
            resume_dir / 'vec_normalize.pkl',
            resume_dir / 'vec_normalize_interrupted.pkl',
            resume_dir.parent / 'vec_normalize.pkl',
            resume_dir.parent / 'vec_normalize_interrupted.pkl',
        ]
        for candidate in vecnorm_candidates:
            if candidate.exists():
                print(f"Loading VecNormalize stats: {candidate}")
                vec_env = VecNormalize.load(str(candidate), vec_env)
                vec_env.training = True
                break
        else:
            print("Warning: no VecNormalize file found — stats reset.")
        # model = PPO.load(resume, env=vec_env, device=device)
        # # Override LR from config, not from checkpoint
        # lr = config['ppo']['learning_rate']
        # model.learning_rate = lr
        # for pg in model.policy.optimizer.param_groups:
        #     pg['lr'] = lr
        # print(f"LR overridden to: {lr}")
        model = PPO.load(
            resume,
            env=vec_env,
            device=device,
            custom_objects={
                'learning_rate': config['ppo']['learning_rate'],
                'clip_range':    config['ppo']['clip_range'],
            }
        )

    else:
        model = PPO(
            policy=config['ppo']['policy'],
            env=vec_env,
            learning_rate=config['ppo']['learning_rate'],
            n_steps=config['ppo']['n_steps'],
            batch_size=config['ppo']['batch_size'],
            n_epochs=config['ppo']['n_epochs'],
            gamma=config['ppo']['gamma'],
            gae_lambda=config['ppo']['gae_lambda'],
            clip_range=config['ppo']['clip_range'],
            clip_range_vf=config['ppo'].get('clip_range_vf'),
            ent_coef=config['ppo']['ent_coef'],
            vf_coef=config['ppo']['vf_coef'],
            max_grad_norm=config['ppo']['max_grad_norm'],
            policy_kwargs=policy_kwargs,
            verbose=config['logging']['verbose'],
            tensorboard_log=str(paths['tensorboard_dir']),
            device=device
        )

    total_params = sum(p.numel() for p in model.policy.parameters())
    print(f"PPO ready | device={model.device} | params={total_params:,}")

    reward_logger = RewardLogger()
    checkpoint_cb = TrainingCallback(
        save_freq=config['training']['save_freq'],
        save_path=str(run_dir / 'checkpoints'),
        name_prefix='ppo_yolo',
        reward_logger=reward_logger
    )

    try:
        model.learn(
            total_timesteps=config['training']['total_timesteps'],
            callback=[checkpoint_cb],
            log_interval=config['training']['log_interval'],
            progress_bar=True
        )

        final_model_path = run_dir / 'final_model'
        model.save(str(final_model_path))
        vec_env.save(str(run_dir / 'vec_normalize.pkl'))
        print(f"\nFinal model saved: {final_model_path}")

        summary = reward_logger.get_summary(window=100)
        with open(run_dir / 'training_summary.txt', 'w') as f:
            f.write("Training Summary\n" + "=" * 60 + "\n")
            for k, v in summary.items():
                f.write(f"{k}: {v}\n")

        print("Training complete.")

    except KeyboardInterrupt:
        print("\nInterrupted — saving checkpoint ...")
        model.save(str(run_dir / 'interrupted_model'))
        vec_env.save(str(run_dir / 'vec_normalize_interrupted.pkl'))

    except Exception as e:
        print(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()
        raise e

    finally:
        print("Closing environment ...")
        vec_env.close()


def evaluate(model_path: str, config_path: str,
             n_episodes: int = 10, vecnorm_path: str = None):
    config = load_config(config_path)
    print("Creating evaluation environment ...")

    env = make_env(config, rank=0, seed=999)()

    print(f"Loading model: {model_path}")
    model   = PPO.load(model_path)
    tracker = EpisodeTracker()

    for episode in range(n_episodes):
        obs, info      = env.reset()
        done           = False
        episode_reward = 0.0
        step           = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done            = terminated or truncated
            episode_reward += reward
            step           += 1

        info['episode_return'] = episode_reward
        info['episode_step']   = step
        tracker.add_episode(info)
        print(f"Episode {episode+1}/{n_episodes}: "
              f"return={episode_reward:.1f}  "
              f"steps={step}  "
              f"reason={info.get('term_reason', '?')}")

    tracker.print_statistics()
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',        type=str,  default='../config/config.yaml')
    parser.add_argument('--mode',          type=str,  choices=['train', 'eval'], default='train')
    parser.add_argument('--resume',        type=str,  default=None)
    parser.add_argument('--model',         type=str,  default=None)
    parser.add_argument('--vecnorm',       type=str,  default=None)
    parser.add_argument('--episodes',      type=int,  default=10)
    parser.add_argument('--sanity-check',  action='store_true',
                        help='Run spawn sanity check before training')
    args = parser.parse_args()

    if args.mode == 'train':
        train(args.config, resume=args.resume, sanity_check=args.sanity_check)
    elif args.mode == 'eval':
        if args.model is None:
            print("Error: --model required for eval mode")
            sys.exit(1)
        evaluate(args.model, args.config,
                 n_episodes=args.episodes, vecnorm_path=args.vecnorm)


if __name__ == '__main__':
    main()