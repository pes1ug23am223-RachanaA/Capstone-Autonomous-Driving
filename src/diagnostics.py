import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from utils.helpers import load_config
from environment.carla_env import CARLAEnv


def main():
    cfg = load_config('../config/config.yaml')
    env = CARLAEnv(cfg)

    obs, info = env.reset()
    print("Episode start")
    max_steps = 500

    prev_s = getattr(env, 'prev_s', 0.0)
    for step in range(max_steps):
        # Sample a deterministic small action to encourage movement
        # steering=0, throttle=0.3, brake=0.0
        action = np.array([0.0, 0.3, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        s = getattr(env, 'current_s', None)
        ds = None if s is None else (s - prev_s)
        v = getattr(env, 'current_velocity', None)

        # perception vector stats
        try:
            from environment.yolo_perception import PERCEPTION_DIM
            percep = obs[:PERCEPTION_DIM]
            percep_n = np.linalg.norm(percep)
            percep_nonzero = np.count_nonzero(percep)
        except Exception:
            percep_n = None
            percep_nonzero = None

        print(f"step={step:03d} s={s:.3f} ds={ds:.4f} v={v:.3f} reward={reward:.3f}",
              f"percep_n={percep_n} percep_nonzero={percep_nonzero}")

        prev_s = s if s is not None else prev_s

        if terminated or truncated:
            print("Episode finished:", info.get('term_reason'), info.get('completion'))
            break

    env.close()


if __name__ == '__main__':
    main()
