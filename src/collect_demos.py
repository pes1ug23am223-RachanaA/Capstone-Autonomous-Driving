"""
Collect expert demonstrations from CARLA autopilot for Behavioural Cloning.

Usage:
    python src/collect_demos.py --config config/config.yaml --steps 50000

Output:
    demos/expert_demos.npz   (obs, actions arrays)

Project structure assumed:
    Capstone_project/
    ├── config/config.yaml
    ├── demos/                  ← created automatically
    └── src/
        ├── collect_demos.py    ← this file
        └── environment/
            ├── carla_env.py
            ├── route_planner.py
            ├── yolo_perception.py
            └── physics_model.py
"""

import sys
import argparse
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import carla

from environment import CARLAEnv
from utils.helpers import load_config


def collect_demonstrations(config_path: str, n_steps: int = 50000,
                            output_path: str = 'demos/expert_demos.npz'):

    config = load_config(config_path)

    # Enable traffic for phase 2 demos
    n_vehicles = config.get('traffic', {}).get('n_vehicles', 5)
    if n_vehicles == 0:
        print("WARNING: n_vehicles=0 in config. Setting to 5 for demo collection.")
        print("         Expert demos need traffic so the policy learns to handle NPCs.")
        config['traffic'] = config.get('traffic', {})
        config['traffic']['n_vehicles'] = 5

    print(f"\n{'='*60}")
    print(f"EXPERT DEMO COLLECTION")
    print(f"{'='*60}")
    print(f"Steps to collect : {n_steps:,}")
    print(f"NPC vehicles     : {config['traffic']['n_vehicles']}")
    print(f"Output           : {output_path}")
    print(f"{'='*60}\n")

    # Create output directory
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Create environment
    print("Initializing CARLA environment ...")
    env = CARLAEnv(config)
    obs, _ = env.reset()

    # Enable autopilot on the agent vehicle
    env.vehicle.set_autopilot(True)
    print("Autopilot enabled on agent vehicle.")

    # Also set up Traffic Manager for smoother autopilot behaviour
    client = carla.Client(
        config['carla']['host'],
        config['carla']['port']
    )
    client.set_timeout(config['carla']['timeout'])
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.global_percentage_speed_difference(-20)   # drive at 80% of speed limit
    env.vehicle.set_autopilot(True, tm.get_port())
    print("Traffic Manager configured.\n")

    # Storage
    obs_list    = []
    action_list = []

    episode      = 0
    step         = 0
    episode_step = 0
    episode_dist = 0.0

    print(f"Collecting demonstrations ...")
    print(f"{'─'*60}")

    while step < n_steps:
        # Tick world — autopilot controls the vehicle, we just observe
        env.world.tick()
        env._update_state()

        # Get observation (what the RL policy would see)
        obs = env._get_observation()

        # Get the action autopilot actually applied
        ctrl = env.vehicle.get_control()
        action = np.array([
            ctrl.steer,
            ctrl.throttle,
            ctrl.brake
        ], dtype=np.float32)

        # Clip to action space bounds
        action[0] = np.clip(action[0],
                            env.action_space.low[0],
                            env.action_space.high[0])
        action[1] = np.clip(action[1], 0.0, 1.0)
        action[2] = np.clip(action[2], 0.0, 1.0)

        # Store only if vehicle is actually moving (filter idle steps)
        if env.current_velocity > 0.5:
            obs_list.append(obs.copy())
            action_list.append(action.copy())

        # Track collision / episode end
        collision_this_step = env.collision_occurred
        env.collision_occurred = False

        ds           = env.current_s - env.prev_s
        episode_dist += max(0.0, ds)
        episode_step += 1
        step         += 1

        # Reset on collision, lane violation, goal, or timeout
        terminated = False
        if collision_this_step:
            terminated = True
            reason = 'collision'
        elif abs(env.current_d) > config['safety']['max_lateral_deviation']:
            terminated = True
            reason = 'lane_violation'
        elif env.route_planner.is_route_complete(
                env.current_s, config['reward']['goal_threshold']):
            terminated = True
            reason = 'goal_reached'
        elif episode_step >= config['episode']['max_steps']:
            terminated = True
            reason = 'timeout'
        else:
            reason = None

        if terminated:
            completion = (env.current_s / max(1.0, env.route_planner.total_length)) * 100.0
            print(f"  Episode {episode+1:3d}: {reason:15s} | "
                  f"steps={episode_step:4d} | "
                  f"completion={completion:.1f}% | "
                  f"demo_steps={len(obs_list):,} / {step:,} collected")

            episode      += 1
            episode_step  = 0
            episode_dist  = 0.0

            # Reset and re-enable autopilot
            obs, _ = env.reset()
            env.vehicle.set_autopilot(True, tm.get_port())

        # Progress report every 5000 steps
        if step % 5000 == 0:
            print(f"  [{step:6d}/{n_steps}]  valid demos collected: {len(obs_list):,}")

    print(f"\n{'─'*60}")
    print(f"Collection complete.")
    print(f"  Total steps      : {step:,}")
    print(f"  Valid demo pairs : {len(obs_list):,}  "
          f"(filtered idle/stationary steps)")
    print(f"  Episodes         : {episode}")

    # Save
    obs_arr    = np.array(obs_list,    dtype=np.float32)   # (N, 31)
    action_arr = np.array(action_list, dtype=np.float32)   # (N, 3)

    np.savez_compressed(str(out_path),
                        observations=obs_arr,
                        actions=action_arr)

    print(f"\nSaved: {out_path}")
    print(f"  observations shape : {obs_arr.shape}")
    print(f"  actions shape      : {action_arr.shape}")
    print(f"\nAction statistics (expert autopilot):")
    print(f"  steer   — mean={action_arr[:,0].mean():+.4f}  "
          f"std={action_arr[:,0].std():.4f}  "
          f"range=[{action_arr[:,0].min():.3f}, {action_arr[:,0].max():.3f}]")
    print(f"  throttle— mean={action_arr[:,1].mean():+.4f}  "
          f"std={action_arr[:,1].std():.4f}  "
          f"range=[{action_arr[:,1].min():.3f}, {action_arr[:,1].max():.3f}]")
    print(f"  brake   — mean={action_arr[:,2].mean():+.4f}  "
          f"std={action_arr[:,2].std():.4f}  "
          f"range=[{action_arr[:,2].min():.3f}, {action_arr[:,2].max():.3f}]")

    env.close()
    return str(out_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Collect expert demos from CARLA autopilot')
    parser.add_argument('--config',  type=str, default='config/config.yaml')
    parser.add_argument('--steps',   type=int, default=50000,
                        help='Number of world ticks to collect from')
    parser.add_argument('--output',  type=str, default='demos/expert_demos.npz')
    args = parser.parse_args()

    collect_demonstrations(
        config_path=args.config,
        n_steps=args.steps,
        output_path=args.output
    )