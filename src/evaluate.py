# """
# Evaluate trained PPO model and generate detailed statistics.
# Usage:
#     python src/evaluate.py --model models/ppo_yolo_TIMESTAMP/checkpoints/ppo_yolo_400000_steps.zip \
#                            --config config/config.yaml \
#                            --episodes 20
# """

# import sys
# from pathlib import Path
# sys.path.insert(0, str(Path(__file__).parent))

# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# import json
# import math

# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# from environment import CARLAEnv
# from utils.helpers import load_config, EpisodeTracker


# def make_eval_env(config, seed=999):
#     def _init():
#         env_config = {**config, 'carla': {**config['carla']}}
#         env = CARLAEnv(env_config)
#         env.reset(seed=seed)
#         return env
#     return _init


# def evaluate_model(model_path: str, config_path: str,
#                    vecnorm_path: str = None,
#                    n_episodes: int = 20,
#                    save_results: bool = True,
#                    render: bool = False):

#     config = load_config(config_path)
#     print(f"\nLoading model : {model_path}")
#     if vecnorm_path:
#         print(f"VecNormalize  : {vecnorm_path}")

#     # Build env
#     print("Creating evaluation environment ...")
#     vec_env = DummyVecEnv([make_eval_env(config, seed=999)])

#     if vecnorm_path and Path(vecnorm_path).exists():
#         vec_env = VecNormalize.load(vecnorm_path, vec_env)
#         vec_env.training    = False   # freeze normalisation stats
#         vec_env.norm_reward = False   # don't normalise rewards during eval
#         print("VecNormalize stats loaded and frozen.")
#     else:
#         print("Warning: no VecNormalize file found — obs will NOT be normalised.")
#         print("         Pass --vecnorm path/to/vec_normalize.pkl for accurate results.")

#     model = PPO.load(model_path, env=vec_env)
#     print(f"Model loaded. Params: {sum(p.numel() for p in model.policy.parameters()):,}")

#     tracker       = EpisodeTracker()
#     all_trajs     = []
#     raw_env       = vec_env.envs[0] if hasattr(vec_env, 'envs') else None

#     print(f"\nRunning {n_episodes} evaluation episodes ...\n")
#     print("=" * 75)

#     for ep in range(n_episodes):
#         obs      = vec_env.reset()
#         done     = False
#         ep_reward = 0.0
#         step     = 0

#         traj = {
#             's': [], 'd': [], 'velocity': [],
#             'theta_err': [], 'power': [], 'rewards': []
#         }

#         while not done:
#             action, _ = model.predict(obs, deterministic=True)
#             # obs, reward, terminated, truncated, info = vec_env.step(action)
#             result = vec_env.step(action)
#             if len(result) == 5:
#                 obs, reward, terminated, truncated, info = result
#             else:
#                 obs, reward, terminated, info = result
#                 truncated = [False]

#             # VecEnv wraps info as list
#             info_dict = info[0] if isinstance(info, list) else info
#             rew_val   = float(reward[0]) if hasattr(reward, '__len__') else float(reward)
#             done      = bool(terminated[0]) if hasattr(terminated, '__len__') else bool(terminated)
#             done      = done or (bool(truncated[0]) if hasattr(truncated, '__len__') else bool(truncated))

#             ep_reward += rew_val
#             step      += 1

#             traj['s'].append(info_dict.get('ds', 0))
#             traj['d'].append(info_dict.get('r_lateral', 0))
#             traj['velocity'].append(info_dict.get('r_speed', 0))
#             traj['theta_err'].append(info_dict.get('r_heading', 0))
#             traj['power'].append(info_dict.get('power', 0))
#             traj['rewards'].append(rew_val)

#             if render and raw_env is not None:
#                 raw_env.render()

#         all_trajs.append(traj)

#         # Pull episode stats from raw env if available
#         ep_info = {}
#         if raw_env is not None:
#             ep_info = {
#                 'episode_return':    ep_reward,
#                 'episode_step':      step,
#                 'distance_traveled': getattr(raw_env, 'distance_traveled', 0.0),
#                 'energy_consumed':   getattr(raw_env, 'energy_consumed', 0.0),
#                 'energy_per_km':     (getattr(raw_env, 'energy_consumed', 0.0) /
#                                       max(0.001, getattr(raw_env, 'distance_traveled', 0.001) / 1000.0)),
#                 'term_reason':       info_dict.get('term_reason', 'unknown'),
#                 'completion':        info_dict.get('completion', 0.0),
#             }
#         else:
#             ep_info = {
#                 'episode_return': ep_reward,
#                 'episode_step':   step,
#                 'term_reason':    info_dict.get('term_reason', 'unknown'),
#                 'completion':     info_dict.get('completion', 0.0),
#             }

#         tracker.add_episode(ep_info)

#         success = '✓' if ep_info['term_reason'] == 'goal_reached' else '✗'
#         print(f"  Ep {ep+1:2d}/{n_episodes}: {success}  "
#               f"Return={ep_reward:8.1f}  |  "
#               f"Steps={step:4d}  |  "
#               f"Completion={ep_info.get('completion', 0.0) or 0.0:5.1f}%  |  "
#               f"Dist={ep_info.get('distance_traveled', 0.0):6.1f}m  |  "
#               f"Energy={ep_info.get('energy_consumed', 0.0)/1000:6.2f}kJ  |  "
#               f"Reason={ep_info['term_reason']}")

#     print("=" * 75)
#     tracker.print_statistics()

#     if save_results:
#         results_dir = Path('evaluation_results')
#         results_dir.mkdir(exist_ok=True)

#         stats = tracker.get_statistics()
#         with open(results_dir / 'evaluation_stats.json', 'w') as f:
#             json.dump(stats, f, indent=2)
#         print(f"\nStats saved : {results_dir / 'evaluation_stats.json'}")

#         plot_trajectories(all_trajs,          save_path=results_dir / 'trajectories.png')
#         plot_distributions(tracker.episodes,  save_path=results_dir / 'distributions.png')
#         print(f"Plots saved : {results_dir}")

#     vec_env.close()
#     return tracker.get_statistics()


# # ======================================================================
# # Plotting
# # ======================================================================

# def plot_trajectories(trajectories, save_path=None):
#     fig, axes = plt.subplots(2, 3, figsize=(16, 10))
#     fig.suptitle('Evaluation — Episode Trajectories', fontsize=15)

#     colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))

#     for traj, col in zip(trajectories, colors):
#         s = np.cumsum(traj['s'])   # reconstruct arc-length from ds

#         axes[0, 0].plot(s, traj['d'],                       alpha=0.6, color=col)
#         axes[0, 1].plot(s, traj['velocity'],                alpha=0.6, color=col)
#         axes[0, 2].plot(s, np.array(traj['power']) / 1000,  alpha=0.6, color=col)
#         axes[1, 0].plot(s, np.degrees(traj['theta_err']),   alpha=0.6, color=col)
#         axes[1, 1].plot(np.cumsum(traj['rewards']),         alpha=0.6, color=col)
#         axes[1, 2].hist(traj['d'], bins=30, alpha=0.4,      color=col)

#     labels  = [('Arc Length s (m)', 'Lateral Deviation d (m)',  'Route Tracking',          True),
#                ('Arc Length s (m)', 'Velocity (m/s)',           'Velocity Profile',         False),
#                ('Arc Length s (m)', 'Power (kW)',               'Power Consumption',        True),
#                ('Arc Length s (m)', 'Heading Error (°)',        'Heading Alignment',        True),
#                ('Step',             'Cumulative Reward',        'Reward Accumulation',      False),
#                ('Lateral Dev d (m)','Frequency',               'Lane-Keeping Distribution', False)]

#     for ax, (xl, yl, title, hline) in zip(axes.flat, labels):
#         ax.set_xlabel(xl);  ax.set_ylabel(yl);  ax.set_title(title)
#         ax.grid(True, alpha=0.3)
#         if hline:
#             ax.axhline(0, color='k', linestyle='--', alpha=0.4, linewidth=1)

#     plt.tight_layout()
#     if save_path:
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         print(f"Trajectory plot saved : {save_path}")
#     else:
#         plt.show()
#     plt.close()


# def plot_distributions(episodes, save_path=None):
#     fig, axes = plt.subplots(2, 3, figsize=(16, 10))
#     fig.suptitle('Evaluation — Performance Distributions', fontsize=15)

#     def hist_with_mean(ax, data, xlabel, title, color='steelblue', divisor=1.0):
#         vals = [v / divisor for v in data]
#         ax.hist(vals, bins=15, color=color, edgecolor='white', alpha=0.85)
#         ax.axvline(np.mean(vals), color='crimson', linestyle='--', linewidth=1.5,
#                    label=f'Mean = {np.mean(vals):.1f}')
#         ax.set_xlabel(xlabel);  ax.set_title(title)
#         ax.set_ylabel('Count');  ax.legend();  ax.grid(True, alpha=0.3)

#     returns   = [ep['episode_return']                   for ep in episodes]
#     lengths   = [ep['episode_step']                     for ep in episodes]
#     energies  = [ep.get('energy_consumed', 0.0)         for ep in episodes]
#     distances = [ep.get('distance_traveled', 0.0)       for ep in episodes]
#     ekm       = [ep.get('energy_per_km', 0.0)           for ep in episodes]
#     reasons   = [ep.get('term_reason', 'unknown')       for ep in episodes]

#     hist_with_mean(axes[0, 0], returns,   'Episode Return',        'Return Distribution',    'steelblue')
#     hist_with_mean(axes[0, 1], lengths,   'Episode Length (steps)','Episode Duration',       'mediumseagreen')
#     hist_with_mean(axes[0, 2], energies,  'Energy Consumed (kJ)',  'Energy Distribution',    'darkorange',  divisor=1000)
#     hist_with_mean(axes[1, 0], distances, 'Distance Traveled (m)', 'Distance Distribution',  'mediumpurple')
#     hist_with_mean(axes[1, 1], ekm,       'Energy/km (kJ/km)',     'Energy Efficiency',      'tomato',      divisor=1000)

#     # Termination reason bar chart
#     reason_counts = {}
#     for r in reasons:
#         reason_counts[r] = reason_counts.get(r, 0) + 1
#     colour_map = {
#         'goal_reached':  'mediumseagreen',
#         'collision':     'tomato',
#         'lane_violation':'darkorange',
#         'timeout':       'steelblue',
#         'unknown':       'grey'
#     }
#     bar_colors = [colour_map.get(r, 'grey') for r in reason_counts]
#     axes[1, 2].bar(reason_counts.keys(), reason_counts.values(), color=bar_colors, edgecolor='white')
#     axes[1, 2].set_xlabel('Termination Reason')
#     axes[1, 2].set_ylabel('Count')
#     axes[1, 2].set_title('Termination Distribution')
#     axes[1, 2].tick_params(axis='x', rotation=30)
#     axes[1, 2].grid(True, axis='y', alpha=0.3)

#     plt.tight_layout()
#     if save_path:
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         print(f"Distribution plot saved : {save_path}")
#     else:
#         plt.show()
#     plt.close()


# if __name__ == '__main__':
#     import argparse

#     parser = argparse.ArgumentParser(description='Evaluate trained PPO model')
#     parser.add_argument('--model',    type=str, required=True,
#                         help='Path to model .zip, e.g. models/ppo_yolo_XYZ/checkpoints/ppo_yolo_400000_steps.zip')
#     parser.add_argument('--config',   type=str, default='config/config.yaml')
#     parser.add_argument('--vecnorm',  type=str, default=None,
#                         help='Path to vec_normalize.pkl (recommended)')
#     parser.add_argument('--episodes', type=int, default=20)
#     parser.add_argument('--render',   action='store_true')
#     parser.add_argument('--no-save',  action='store_true')
#     args = parser.parse_args()

#     # Auto-detect vecnorm if not supplied
#     if args.vecnorm is None:
#         model_dir = Path(args.model).parent.parent
#         candidates = [
#             model_dir / 'vec_normalize.pkl',
#             model_dir / 'vec_normalize_interrupted.pkl',
#         ]
#         for c in candidates:
#             if c.exists():
#                 args.vecnorm = str(c)
#                 print(f"Auto-detected VecNormalize: {args.vecnorm}")
#                 break

#     evaluate_model(
#         model_path=args.model,
#         config_path=args.config,
#         vecnorm_path=args.vecnorm,
#         n_episodes=args.episodes,
#         save_results=not args.no_save,
#         render=args.render
#     )

"""
Evaluate trained PPO model and generate detailed statistics.
Usage:
    python src/evaluate.py --model models/ppo_yolo_TIMESTAMP/checkpoints/ppo_yolo_400000_steps \
                           --config config/config.yaml \
                           --episodes 20
"""
import carla
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import json

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environment import CARLAEnv
from utils.helpers import load_config, EpisodeTracker
from action_smoother import ActionSmoother


def make_eval_env(config, seed=999):
    def _init():
        env = CARLAEnv({**config, 'carla': {**config['carla']}})
        env.reset(seed=seed)
        return env
    return _init


# def make_eval_env(config, seed=999):
#     def _init():
#         env = CARLAEnv({**config, 'carla': {**config['carla']}})
#         env.reset(seed=seed)

#         # Set foggy weather
#         world = env._world  # Access the CARLA world from the environment
#         weather = carla.WeatherParameters(
#             cloudiness=80.0,
#             precipitation=0.0,
#             fog_density=100.0,
#             fog_distance=10.0,
#             wetness=0.0,
#             sun_altitude_angle=45.0
#         )
#         world.set_weather(weather)

#         return env
#     return _init


def evaluate_model(model_path: str, config_path: str,
                   vecnorm_path: str = None,
                   n_episodes: int = 20,
                   save_results: bool = True,
                   render: bool = False,
                   smooth_actions: bool = True):

    config = load_config(config_path)
    print(f"\nLoading model : {model_path}")

    vec_env = DummyVecEnv([make_eval_env(config, seed=999)])

    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training    = False
        vec_env.norm_reward = False
        print("VecNormalize stats loaded and frozen.")
    else:
        print("Warning: no VecNormalize — obs will NOT be normalised.")

    model   = PPO.load(model_path, env=vec_env)
    smoother = ActionSmoother(steer_alpha=0.35, throttle_alpha=0.20)

    # Unwrap VecNormalize → DummyVecEnv → CARLAEnv
    def _unwrap(env):
        if hasattr(env, 'venv'):  # VecNormalize layer
            return _unwrap(env.venv)
        if hasattr(env, 'envs'):  # DummyVecEnv layer
            return env.envs[0]
        return env
    raw_env = _unwrap(vec_env)

    print(f"Model loaded. Params: {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"Action smoothing: {'ON (steer_alpha=0.35)' if smooth_actions else 'OFF'}\n")

    tracker   = EpisodeTracker()
    all_trajs = []

    print(f"Running {n_episodes} evaluation episodes ...")
    print("=" * 75)

    for ep in range(n_episodes):
        obs  = vec_env.reset()
        smoother.reset()
        done = False
        ep_reward = 0.0
        step = 0

        traj = {'s': [], 'd': [], 'velocity': [],
                'theta_err': [], 'power': [], 'rewards': [],
                'speed_ms': []}

        while not done:
            raw_action, _ = model.predict(obs, deterministic=True)

            # Apply steering smoothing
            if smooth_actions:
                action_np = raw_action[0] if hasattr(raw_action, '__len__') else raw_action
                smoothed  = smoother.smooth(action_np)
                action    = np.array([smoothed], dtype=np.float32)
            else:
                action = raw_action

            result = vec_env.step(action)
            if len(result) == 5:
                obs, reward, terminated, truncated, info = result
            else:
                obs, reward, terminated, info = result
                truncated = [False]

            info_dict = info[0] if isinstance(info, list) else info
            rew_val   = float(reward[0]) if hasattr(reward, '__len__') else float(reward)
            done      = bool(terminated[0]) if hasattr(terminated, '__len__') else bool(terminated)
            done      = done or (bool(truncated[0]) if hasattr(truncated, '__len__') else bool(truncated))

            ep_reward += rew_val
            step      += 1

            traj['s'].append(info_dict.get('ds', 0))
            traj['d'].append(info_dict.get('r_lateral', 0))
            traj['velocity'].append(info_dict.get('r_speed', 0))
            traj['theta_err'].append(info_dict.get('r_heading', 0))
            traj['power'].append(info_dict.get('power', 0))
            traj['rewards'].append(rew_val)
            traj['speed_ms'].append(info_dict.get('speed', 0.0))

            if render and raw_env is not None:
                raw_env.render()

        all_trajs.append(traj)

        ep_info = {
            'episode_return':    ep_reward,
            'episode_step':      step,
            'distance_traveled': getattr(raw_env, 'distance_traveled', 0.0),
            'energy_consumed':   getattr(raw_env, 'energy_consumed',   0.0),
            'energy_per_km':     (getattr(raw_env, 'energy_consumed', 0.0) /
                                  max(0.001, getattr(raw_env, 'distance_traveled', 0.001) / 1000.0)),
            'term_reason':       info_dict.get('term_reason', 'unknown'),
            'completion':        info_dict.get('completion', 0.0),
            'mean_speed_ms':     float(np.mean(traj['speed_ms'])) if traj['speed_ms'] else 0.0,
            'max_speed_ms':      float(np.max(traj['speed_ms']))  if traj['speed_ms'] else 0.0,
        }
        tracker.add_episode(ep_info)

        success = '✓' if ep_info['term_reason'] == 'goal_reached' else '✗'
        print(f"  Ep {ep+1:2d}/{n_episodes}: {success}  "
              f"Return={ep_reward:8.1f}  |  "
              f"Steps={step:4d}  |  "
              f"Completion={ep_info.get('completion') or 0.0:5.1f}%  |  "
              f"AvgSpd={ep_info['mean_speed_ms']*3.6:5.1f}km/h  |  "
              f"MaxSpd={ep_info['max_speed_ms']*3.6:5.1f}km/h  |  "
              f"Energy={ep_info.get('energy_consumed', 0.0)/1000:5.2f}kJ  |  "
              f"Reason={ep_info['term_reason']}")

    print("=" * 75)
    tracker.print_statistics()

    if save_results:
        results_dir = Path('evaluation_results')
        results_dir.mkdir(exist_ok=True)
        stats = tracker.get_statistics()
        with open(results_dir / 'evaluation_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)
        plot_trajectories(all_trajs,         save_path=results_dir / 'trajectories.png')
        plot_distributions(tracker.episodes, save_path=results_dir / 'distributions.png')
        print(f"\nResults saved to: {results_dir}/")

    vec_env.close()
    return tracker.get_statistics()


def plot_trajectories(trajectories, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Evaluation — Episode Trajectories', fontsize=15)
    colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))

    for traj, col in zip(trajectories, colors):
        s = np.cumsum(traj['s'])
        axes[0, 0].plot(s, traj['d'],                       alpha=0.6, color=col)
        axes[0, 1].plot(s, traj['velocity'],                alpha=0.6, color=col)
        axes[0, 2].plot(s, np.array(traj['power']) / 1000, alpha=0.6, color=col)
        axes[1, 0].plot(s, np.degrees(traj['theta_err']),  alpha=0.6, color=col)
        axes[1, 1].plot(np.cumsum(traj['rewards']),        alpha=0.6, color=col)
        axes[1, 2].hist(traj['d'], bins=30, alpha=0.4,     color=col)

    labels = [
        ('Arc Length s (m)', 'Lateral Deviation d (m)', 'Route Tracking',           True),
        ('Arc Length s (m)', 'Velocity (m/s)',          'Velocity Profile',          False),
        ('Arc Length s (m)', 'Power (kW)',              'Power Consumption',         True),
        ('Arc Length s (m)', 'Heading Error (°)',       'Heading Alignment',         True),
        ('Step',             'Cumulative Reward',       'Reward Accumulation',       False),
        ('Lateral Dev d (m)','Frequency',              'Lane-Keeping Distribution',  False),
    ]
    for ax, (xl, yl, title, hline) in zip(axes.flat, labels):
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if hline:
            ax.axhline(0, color='k', linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_distributions(episodes, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Evaluation — Performance Distributions', fontsize=15)

    def hist_mean(ax, data, xlabel, title, color='steelblue', div=1.0):
        vals = [v / div for v in data]
        ax.hist(vals, bins=15, color=color, edgecolor='white', alpha=0.85)
        ax.axvline(np.mean(vals), color='crimson', linestyle='--', linewidth=1.5,
                   label=f'Mean={np.mean(vals):.1f}')
        ax.set_xlabel(xlabel); ax.set_title(title)
        ax.set_ylabel('Count'); ax.legend(); ax.grid(True, alpha=0.3)

    hist_mean(axes[0,0], [e['episode_return']              for e in episodes], 'Return',           'Return Distribution',    'steelblue')
    hist_mean(axes[0,1], [e['episode_step']                for e in episodes], 'Steps',            'Episode Duration',       'mediumseagreen')
    hist_mean(axes[0,2], [e.get('energy_consumed', 0)/1000 for e in episodes], 'Energy (kJ)',      'Energy Distribution',    'darkorange')
    hist_mean(axes[1,0], [e.get('distance_traveled', 0)    for e in episodes], 'Distance (m)',     'Distance Distribution',  'mediumpurple')
    hist_mean(axes[1,1], [e.get('energy_per_km', 0)/1000   for e in episodes], 'Energy/km (kJ/km)','Energy Efficiency',      'tomato')

    reasons = [e.get('term_reason', 'unknown') for e in episodes]
    reason_counts = {}
    for r in reasons:
        reason_counts[r] = reason_counts.get(r, 0) + 1
    colour_map = {'goal_reached': 'mediumseagreen', 'collision': 'tomato',
                  'lane_violation': 'darkorange', 'timeout': 'steelblue', 'unknown': 'grey'}
    axes[1,2].bar(reason_counts.keys(), reason_counts.values(),
                  color=[colour_map.get(r,'grey') for r in reason_counts],
                  edgecolor='white')
    axes[1,2].set_xlabel('Termination Reason'); axes[1,2].set_ylabel('Count')
    axes[1,2].set_title('Termination Distribution')
    axes[1,2].tick_params(axis='x', rotation=30)
    axes[1,2].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',       type=str, required=True)
    parser.add_argument('--config',      type=str, default='config/config.yaml')
    parser.add_argument('--vecnorm',     type=str, default=None)
    parser.add_argument('--episodes',    type=int, default=20)
    parser.add_argument('--render',      action='store_true')
    parser.add_argument('--no-save',     action='store_true')
    parser.add_argument('--no-smooth',   action='store_true',
                        help='Disable action smoothing')
    args = parser.parse_args()

    if args.vecnorm is None:
        model_dir  = Path(args.model).parent.parent
        candidates = [model_dir / 'vec_normalize.pkl',
                      model_dir / 'vec_normalize_interrupted.pkl']
        for c in candidates:
            if c.exists():
                args.vecnorm = str(c)
                print(f"Auto-detected VecNormalize: {args.vecnorm}")
                break

    evaluate_model(
        model_path=args.model,
        config_path=args.config,
        vecnorm_path=args.vecnorm,
        n_episodes=args.episodes,
        save_results=not args.no_save,
        render=args.render,
        smooth_actions=not args.no_smooth,
    )