# """
# Teleoperation Demo Collection — Drive manually and record demonstrations.

# Controls:
#     W          : Throttle
#     S          : Brake
#     A          : Steer left
#     D          : Steer right
#     SPACE      : Release all (coast)
#     R          : Reset episode
#     Q / ESC    : Save and quit

# Usage:
#     python src/teleop_collect.py --config config/config.yaml --output demos/human_demos.npz

# Requirements:
#     pip install pygame
# """

# import sys
# import argparse
# from pathlib import Path
# sys.path.insert(0, str(Path(__file__).parent))

# import numpy as np
# import pygame
# import cv2

# from environment import CARLAEnv
# from utils.helpers import load_config


# # Control sensitivity
# STEER_STEP    = 0.05   # how much steer changes per frame
# STEER_DECAY   = 0.85   # steer returns to center when key released
# THROTTLE_STEP = 0.08
# BRAKE_STEP    = 0.10


# def collect_teleop(config_path: str, output_path: str):

#     config = load_config(config_path)

#     out_path = Path(output_path)
#     out_path.parent.mkdir(parents=True, exist_ok=True)

#     # Init pygame for keyboard input
#     pygame.init()
#     screen = pygame.display.set_mode((400, 200))
#     pygame.display.set_caption('CARLA Teleoperation — W/A/S/D to drive, Q to save & quit')
#     font = pygame.font.SysFont('monospace', 16)

#     print(f"\n{'='*60}")
#     print(f"TELEOPERATION DEMO COLLECTION")
#     print(f"{'='*60}")
#     print(f"Controls:")
#     print(f"  W        : Throttle")
#     print(f"  S        : Brake")
#     print(f"  A / D    : Steer left / right")
#     print(f"  SPACE    : Coast (release all)")
#     print(f"  R        : Reset episode")
#     print(f"  Q / ESC  : Save and quit")
#     print(f"Output: {output_path}")
#     print(f"{'='*60}\n")

#     print("Initializing CARLA environment ...")
#     env = CARLAEnv(config)
#     obs, _ = env.reset()

#     obs_list    = []
#     action_list = []
#     episode     = 0
#     step        = 0
#     ep_step     = 0

#     steer    = 0.0
#     throttle = 0.0
#     brake    = 0.0

#     steering_limit = float(config.get('action', {}).get('steering_limit', 0.3))

#     print("Environment ready. Start driving!\n")
#     clock = pygame.time.Clock()
#     running = True

#     while running:

#         clock.tick(25)   # 25 FPS to match simulation

#         # ── Handle pygame events ─────────────────────────────────────
#         for event in pygame.event.get():
#             if event.type == pygame.QUIT:
#                 running = False
#             if event.type == pygame.KEYDOWN:
#                 if event.key in (pygame.K_q, pygame.K_ESCAPE):
#                     running = False
#                 if event.key == pygame.K_r:
#                     print(f"  Manual reset at step {ep_step}, completion unknown")
#                     ep_step = 0
#                     obs, _ = env.reset()
#                     steer = throttle = brake = 0.0

#         # ── Read held keys ───────────────────────────────────────────
#         keys = pygame.key.get_pressed()

#         if keys[pygame.K_a]:
#             steer = max(-steering_limit, steer - STEER_STEP)
#         elif keys[pygame.K_d]:
#             steer = min( steering_limit, steer + STEER_STEP)
#         else:
#             steer *= STEER_DECAY   # return to center

#         if keys[pygame.K_w]:
#             throttle = min(1.0, throttle + THROTTLE_STEP)
#             brake    = 0.0
#         elif keys[pygame.K_s]:
#             brake    = min(1.0, brake + BRAKE_STEP)
#             throttle = 0.0
#         elif keys[pygame.K_SPACE]:
#             throttle = 0.0
#             brake    = 0.0
#         else:
#             throttle = max(0.0, throttle - THROTTLE_STEP * 0.5)
#             brake    = max(0.0, brake    - BRAKE_STEP    * 0.5)

#         action = np.array([steer, throttle, brake], dtype=np.float32)

#         # ── Step environment ─────────────────────────────────────────
#         next_obs, reward, terminated, truncated, info = env.step(action)

#         # Store if moving
#         if env.current_velocity > 0.3:
#             obs_list.append(obs.copy())
#             action_list.append(action.copy())

#         obs      = next_obs
#         step    += 1
#         ep_step += 1

#         # Show camera feed
#         if env.latest_frame is not None:
#             frame_bgr = cv2.cvtColor(env.latest_frame, cv2.COLOR_RGB2BGR)
#             cv2.imshow('CARLA Camera — Drive!', frame_bgr)
#             cv2.waitKey(1)

#         # ── Episode end ──────────────────────────────────────────────
#         done = terminated or truncated
#         if done:
#             reason     = info.get('term_reason', 'unknown')
#             completion = info.get('completion') or 0.0
#             print(f"  Ep {episode+1:3d}: {reason:15s} | "
#                   f"steps={ep_step:4d} | "
#                   f"completion={completion:.1f}% | "
#                   f"demos={len(obs_list):,} total")
#             episode += 1
#             ep_step  = 0
#             obs, _   = env.reset()
#             steer = throttle = brake = 0.0

#         # ── Update pygame display ────────────────────────────────────
#         screen.fill((30, 30, 30))
#         lines = [
#             f"Episode : {episode+1}   Step : {ep_step}",
#             f"Demos   : {len(obs_list):,}",
#             f"Steer   : {steer:+.3f}",
#             f"Throttle: {throttle:.3f}",
#             f"Brake   : {brake:.3f}",
#             f"Speed   : {env.current_velocity:.1f} m/s",
#             f"d       : {env.current_d:.3f} m",
#             f"",
#             f"W/S=throttle/brake  A/D=steer",
#             f"R=reset  Q=save & quit",
#         ]
#         for i, line in enumerate(lines):
#             surf = font.render(line, True, (220, 220, 220))
#             screen.blit(surf, (10, 10 + i * 18))
#         pygame.display.flip()

#     # ── Save ─────────────────────────────────────────────────────────
#     pygame.quit()
#     cv2.destroyAllWindows()

#     if len(obs_list) == 0:
#         print("No demos collected — nothing saved.")
#         env.close()
#         return

#     obs_arr    = np.array(obs_list,    dtype=np.float32)
#     action_arr = np.array(action_list, dtype=np.float32)
#     np.savez_compressed(str(out_path), observations=obs_arr, actions=action_arr)

#     print(f"\n{'─'*60}")
#     print(f"Saved {len(obs_list):,} demo pairs to {output_path}")
#     print(f"  steer    mean={action_arr[:,0].mean():+.4f}  std={action_arr[:,0].std():.4f}")
#     print(f"  throttle mean={action_arr[:,1].mean():+.4f}  std={action_arr[:,1].std():.4f}")
#     print(f"  brake    mean={action_arr[:,2].mean():+.4f}  std={action_arr[:,2].std():.4f}")

#     env.close()


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', type=str, default='config/config.yaml')
#     parser.add_argument('--output', type=str, default='demos/human_demos.npz')
#     args = parser.parse_args()

#     collect_teleop(config_path=args.config, output_path=args.output)
"""
Teleoperation Demo Collection — Drive manually and record demonstrations.

Controls:
    W          : Throttle
    S          : Brake
    A          : Steer left
    D          : Steer right
    SPACE      : Coast
    R          : Reset episode
    Q / ESC    : Save and quit

Usage:
    python src/teleop_collect.py --config config/config.yaml --output demos/human_demos.npz

Requirements:
    pip install pygame
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pygame
import cv2

from environment import CARLAEnv
from utils.helpers import load_config
from action_smoother import ActionSmoother


STEER_STEP    = 0.04
STEER_DECAY   = 0.80
THROTTLE_STEP = 0.07
BRAKE_STEP    = 0.10


def collect_teleop(config_path: str, output_path: str):

    config   = load_config(config_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pygame.init()
    screen = pygame.display.set_mode((420, 220))
    pygame.display.set_caption('CARLA Teleop — W/A/S/D | R=reset | Q=save & quit')
    font   = pygame.font.SysFont('monospace', 16)

    print(f"\n{'='*60}")
    print(f"TELEOPERATION DEMO COLLECTION")
    print(f"{'='*60}")
    print(f"Controls: W=throttle  S=brake  A/D=steer  R=reset  Q=quit")
    print(f"Steering smoothing ON (feels more like a real car)")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")

    print("Initializing CARLA environment ...")
    env     = CARLAEnv(config)
    obs, _  = env.reset()
    smoother = ActionSmoother(steer_alpha=0.40, throttle_alpha=0.25)

    obs_list    = []
    action_list = []
    episode     = 0
    step        = 0
    ep_step     = 0

    raw_steer    = 0.0
    raw_throttle = 0.0
    raw_brake    = 0.0

    steering_limit = float(config.get('action', {}).get('steering_limit', 0.3))

    print("Environment ready. Start driving!\n")
    clock   = pygame.time.Clock()
    running = True

    while running:
        clock.tick(25)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                if event.key == pygame.K_r:
                    print(f"  Manual reset | ep_step={ep_step} | demos={len(obs_list):,}")
                    ep_step = 0
                    obs, _  = env.reset()
                    smoother.reset()
                    raw_steer = raw_throttle = raw_brake = 0.0

        keys = pygame.key.get_pressed()

        if keys[pygame.K_a]:
            raw_steer = max(-steering_limit, raw_steer - STEER_STEP)
        elif keys[pygame.K_d]:
            raw_steer = min( steering_limit, raw_steer + STEER_STEP)
        else:
            raw_steer *= STEER_DECAY

        if keys[pygame.K_w]:
            raw_throttle = min(1.0, raw_throttle + THROTTLE_STEP)
            raw_brake    = 0.0
        elif keys[pygame.K_s]:
            raw_brake    = min(1.0, raw_brake + BRAKE_STEP)
            raw_throttle = 0.0
        elif keys[pygame.K_SPACE]:
            raw_throttle = 0.0
            raw_brake    = 0.0
        else:
            raw_throttle = max(0.0, raw_throttle - THROTTLE_STEP * 0.5)
            raw_brake    = max(0.0, raw_brake    - BRAKE_STEP    * 0.5)

        raw_action = np.array([raw_steer, raw_throttle, raw_brake], dtype=np.float32)
        action     = smoother.smooth(raw_action)

        next_obs, reward, terminated, truncated, info = env.step(action)

        if env.current_velocity > 0.3:
            obs_list.append(obs.copy())
            action_list.append(action.copy())

        obs      = next_obs
        step    += 1
        ep_step += 1

        if env.latest_frame is not None:
            frame_bgr = cv2.cvtColor(env.latest_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow('CARLA Camera — Drive!', frame_bgr)
            cv2.waitKey(1)

        done = terminated or truncated
        if done:
            reason     = info.get('term_reason', 'unknown') if isinstance(info, dict) else \
                         info[0].get('term_reason', 'unknown')
            completion = (info.get('completion') or 0.0) if isinstance(info, dict) else \
                         (info[0].get('completion') or 0.0)
            print(f"  Ep {episode+1:3d}: {reason:15s} | "
                  f"steps={ep_step:4d} | completion={completion:.1f}% | "
                  f"demos={len(obs_list):,}")
            episode += 1
            ep_step  = 0
            obs, _   = env.reset()
            smoother.reset()
            raw_steer = raw_throttle = raw_brake = 0.0

        # pygame HUD
        screen.fill((25, 25, 25))
        lines = [
            f"Episode  : {episode+1}     Step : {ep_step}",
            f"Demos    : {len(obs_list):,}",
            f"",
            f"Steer    raw={raw_steer:+.3f}  smooth={action[0]:+.3f}",
            f"Throttle raw={raw_throttle:.3f}   smooth={action[1]:.3f}",
            f"Brake    raw={raw_brake:.3f}   smooth={action[2]:.3f}",
            f"Speed    : {env.current_velocity:.1f} m/s",
            f"d        : {env.current_d:.3f} m",
            f"",
            f"W/S=throttle/brake   A/D=steer",
            f"R=reset   Q=save & quit",
        ]
        for i, line in enumerate(lines):
            surf = font.render(line, True, (210, 210, 210))
            screen.blit(surf, (10, 8 + i * 18))
        pygame.display.flip()

    pygame.quit()
    cv2.destroyAllWindows()

    if len(obs_list) == 0:
        print("No demos collected.")
        env.close()
        return

    obs_arr    = np.array(obs_list,    dtype=np.float32)
    action_arr = np.array(action_list, dtype=np.float32)
    np.savez_compressed(str(out_path), observations=obs_arr, actions=action_arr)

    print(f"\n{'─'*60}")
    print(f"Saved {len(obs_list):,} demos to {output_path}")
    print(f"  steer    mean={action_arr[:,0].mean():+.4f}  std={action_arr[:,0].std():.4f}")
    print(f"  throttle mean={action_arr[:,1].mean():+.4f}  std={action_arr[:,1].std():.4f}")
    print(f"  brake    mean={action_arr[:,2].mean():+.4f}  std={action_arr[:,2].std():.4f}")

    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--output', type=str, default='demos/human_demos.npz')
    args = parser.parse_args()
    collect_teleop(config_path=args.config, output_path=args.output)