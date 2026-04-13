"""
Utility functions and helpers for CARLA PPO training.
"""

import yaml
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_config(config: Dict, save_path: str):
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)


def setup_directories(config: Dict) -> Dict[str, Path]:
    paths = {}
    for key in ['models_dir', 'logs_dir', 'tensorboard_dir', 'checkpoints_dir']:
        path = Path(config['paths'][key])
        path.mkdir(parents=True, exist_ok=True)
        paths[key] = path
    return paths


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


class RewardLogger:

    def __init__(self):
        self.reset()

    def reset(self):
        self.episode_lengths  = []
        self.episode_returns  = []
        self.success_flags    = []
        self.step_components: Dict[str, list] = {
            'r_progress': [], 'r_speed': [], 'r_energy': [],
            'r_lateral':  [], 'r_heading': [], 'r_still': [],
            'r_collision': [], 'r_lane': [], 'ds': [], 'power': []
        }

    def log_step(self, components: Dict):
        for key in self.step_components:
            if key in components:
                self.step_components[key].append(components[key])

    def log_episode(self, length: int, total_return: float, success: bool):
        self.episode_lengths.append(length)
        self.episode_returns.append(total_return)
        self.success_flags.append(1.0 if success else 0.0)

    def get_summary(self, window: int = 100) -> Dict:
        if not self.episode_returns:
            return {}

        recent_returns = self.episode_returns[-window:]
        recent_lengths = self.episode_lengths[-window:]
        recent_success = self.success_flags[-window:]

        summary = {
            'mean_return':  float(np.mean(recent_returns)),
            'std_return':   float(np.std(recent_returns)),
            'mean_length':  float(np.mean(recent_lengths)),
            'success_rate': float(np.mean(recent_success)) if recent_success else 0.0
        }

        for key, vals in self.step_components.items():
            if vals:
                summary[f'mean_{key}'] = float(np.mean(vals[-window * 200:]))

        return summary


class EpisodeTracker:

    def __init__(self):
        self.episodes = []

    def add_episode(self, info: Dict):
        self.episodes.append(info)

    def get_statistics(self) -> Dict:
        if not self.episodes:
            return {}

        returns       = [ep.get('episode_return', 0.0)    for ep in self.episodes]
        lengths       = [ep.get('episode_step',   0)       for ep in self.episodes]
        distances     = [ep.get('distance_traveled', 0.0)  for ep in self.episodes]
        energies      = [ep.get('energy_consumed', 0.0)    for ep in self.episodes]
        e_per_km      = [ep.get('energy_per_km',   0.0)    for ep in self.episodes]
        mean_speeds   = [ep.get('mean_speed_ms',   0.0)    for ep in self.episodes]
        max_speeds    = [ep.get('max_speed_ms',    0.0)    for ep in self.episodes]
        successes     = [ep.get('term_reason') == 'goal_reached' for ep in self.episodes]
        collisions    = [ep.get('term_reason') == 'collision'    for ep in self.episodes]
        lane_viols    = [ep.get('term_reason') == 'lane_violation' for ep in self.episodes]

        return {
            'num_episodes':        len(self.episodes),
            'mean_return':         float(np.mean(returns)),
            'std_return':          float(np.std(returns)),
            'mean_length':         float(np.mean(lengths)),
            'mean_distance':       float(np.mean(distances)),
            'mean_energy':         float(np.mean(energies)),
            'mean_energy_per_km':  float(np.mean(e_per_km)),
            'mean_speed_kmh':      float(np.mean(mean_speeds)) * 3.6,
            'max_speed_kmh':       float(np.max(max_speeds))   * 3.6,
            'success_rate':        float(np.mean(successes)),
            'collision_rate':      float(np.mean(collisions)),
            'lane_violation_rate': float(np.mean(lane_viols)),
        }

    def print_statistics(self):
        stats = self.get_statistics()
        if not stats:
            print("No episodes tracked.")
            return
        print("\n" + "=" * 60)
        print(f"{'Evaluation Statistics':^60}")
        print("=" * 60)
        print(f"Episodes:             {stats['num_episodes']}")
        print(f"Success Rate:         {stats['success_rate'] * 100:.1f}%")
        print(f"Collision Rate:       {stats['collision_rate'] * 100:.1f}%")
        print(f"Lane Violation Rate:  {stats['lane_violation_rate'] * 100:.1f}%")
        print(f"Mean Return:          {stats['mean_return']:.2f} ± {stats['std_return']:.2f}")
        print(f"Mean Episode Length:  {stats['mean_length']:.1f} steps")
        print(f"Mean Distance:        {stats['mean_distance']:.1f} m")
        print(f"Mean Energy:          {stats['mean_energy']:.1f} J")
        print(f"Mean Energy/km:       {stats['mean_energy_per_km']:.1f} kJ/km")
        print(f"Mean Speed:           {stats['mean_speed_kmh']:.1f} km/h")
        print(f"Max Speed:            {stats['max_speed_kmh']:.1f} km/h")
        print("=" * 60 + "\n")

    def reset(self):
        self.episodes = []


def print_config_summary(config: Dict):
    print("\n" + "=" * 60)
    print(f"{'Configuration Summary':^60}")
    print("=" * 60)

    print("\nCARLA:")
    print(f"  Town:      {config['carla']['town']}")
    print(f"  Timestep:  {config['carla']['delta_seconds']}s  "
          f"({1 / config['carla']['delta_seconds']:.0f} FPS)")

    print("\nVehicle:")
    print(f"  Blueprint: {config['vehicle']['blueprint']}")
    print(f"  Mass:      {config['vehicle']['mass']} kg")

    print("\nCamera:")
    cam = config['sensors']['camera']
    print(f"  Resolution: {cam['width']}x{cam['height']}  FOV: {cam['fov']}°")

    print("\nYOLO:")
    yolo = config.get('yolo', {})
    print(f"  Model:     {yolo.get('model', 'N/A')}")
    print(f"  Conf:      {yolo.get('conf_threshold', 'N/A')}")
    print(f"  Device:    {yolo.get('device', 'N/A')}")
    print(f"  Imgsz:     {yolo.get('imgsz', 'N/A')}")

    print("\nObservation:")
    print(f"  Dim: {config.get('observation', {}).get('obs_dim', 31)}  (25 YOLO + 6 scalar)")

    print("\nReward Weights:")
    r = config['reward']
    print(f"  alpha_progress:  {r['alpha_progress']}")
    print(f"  lambda_lateral:  {r['lambda_lateral']}")
    print(f"  lambda_heading:  {r['lambda_heading']}")
    print(f"  collision:       {r['collision_penalty']}")
    print(f"  goal_reached:    {r['goal_reached_reward']}")

    print("\nPPO:")
    p = config['ppo']
    print(f"  lr={p['learning_rate']}  batch={p['batch_size']}  "
          f"n_steps={p['n_steps']}  epochs={p['n_epochs']}")

    print("\nTraining:")
    t = config['training']
    print(f"  total_timesteps: {t['total_timesteps']:,}")
    print(f"  seed:            {t['seed']}")
    print("=" * 60 + "\n")