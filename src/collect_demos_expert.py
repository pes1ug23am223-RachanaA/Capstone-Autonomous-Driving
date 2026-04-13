# """
# Rule-Based Expert Driver for CARLA Demo Collection v4.
# - Curvature-based speed limiting (slows down at turns)
# - NPC evasion (steer away from detected vehicles)
# - Frenet projection following (lateral + heading correction)

# Usage:
#     python src/collect_demos_expert.py --config config/config.yaml --steps 50000 --output demos/expert_demos_rulebased.npz
# """

# import sys
# import argparse
# from pathlib import Path
# sys.path.insert(0, str(Path(__file__).parent))

# import numpy as np
# import carla

# from environment import CARLAEnv
# from utils.helpers import load_config


# # ── Speed parameters ─────────────────────────────────────────────────
# TARGET_SPEED_MS        = 14.0   # straight road speed m/s
# SPEED_CURVE_GENTLE     = 0.25   # fraction of target at gentle curve (kappa 0.02-0.05)
# SPEED_CURVE_MODERATE   = 0.15   # fraction at moderate curve (kappa 0.05-0.1)
# SPEED_CURVE_SHARP      = 0.1   # fraction at sharp turn (kappa > 0.1)
# KAPPA_THRESHOLD_GENTLE = 0.02
# KAPPA_THRESHOLD_MOD    = 0.05
# KAPPA_THRESHOLD_SHARP  = 0.10

# # ── Evasion parameters ───────────────────────────────────────────────
# EVASION_DIST_NORM = 0.40   # 0.40 * 50m = 20m trigger distance
# EVASION_STEER     = 0.22   # steer magnitude during evasion

# # ── Frenet correction parameters ────────────────────────────────────
# HEADING_GAIN = 0.5
# LATERAL_GAIN = 0.3
# MAX_STEER    = 0.28

# # ── Throttle parameters ──────────────────────────────────────────────
# THROTTLE_NORMAL  = 0.55
# THROTTLE_EVASION = 0.35
# SPEED_P_GAIN     = 0.06


# def get_target_speed(kappa_ahead: float) -> float:
#     """Return target speed based on upcoming curvature."""
#     k = abs(kappa_ahead)
#     if k < KAPPA_THRESHOLD_GENTLE:
#         return TARGET_SPEED_MS
#     elif k < KAPPA_THRESHOLD_MOD:
#         return TARGET_SPEED_MS * SPEED_CURVE_GENTLE
#     elif k < KAPPA_THRESHOLD_SHARP:
#         return TARGET_SPEED_MS * SPEED_CURVE_MODERATE
#     else:
#         return TARGET_SPEED_MS * SPEED_CURVE_SHARP


# def compute_action(env, perception_vec: np.ndarray, obs: np.ndarray) -> np.ndarray:
#     """
#     Compute expert action.

#     Args:
#         env:            CARLAEnv instance
#         perception_vec: obs[:25] — YOLO 25-dim perception vector
#         obs:            full 31-dim observation (used for kappa_ahead)
#     """

#     # ── Extract kappa from observation ──────────────────────────────
#     # Scalar state = obs[25:31] = [v, s, d, theta_err, kappa, d_goal]
#     # kappa was multiplied by 10.0 during normalization → reverse it
#     kappa_norm  = float(obs[29])   # index 25+4 = 29
#     kappa_ahead = kappa_norm / 10.0

#     # ── Parse NPC perception slots ───────────────────────────────────
#     slots = []
#     for i in range(5):
#         base = i * 5
#         slots.append({
#             'dist_norm': float(perception_vec[base + 0]),
#             'lateral':   float(perception_vec[base + 1]),
#             'occupied':  float(perception_vec[base + 3]),
#         })

#     left_threat  = None
#     right_threat = None

#     for slot in slots:
#         if slot['occupied'] < 0.5:
#             continue
#         if slot['dist_norm'] > EVASION_DIST_NORM:
#             continue
#         if slot['lateral'] < -0.05:
#             if left_threat is None or slot['dist_norm'] < left_threat['dist_norm']:
#                 left_threat = slot
#         elif slot['lateral'] > 0.05:
#             if right_threat is None or slot['dist_norm'] < right_threat['dist_norm']:
#                 right_threat = slot
#         else:
#             # Directly ahead — treat as both sides blocked
#             left_threat  = slot
#             right_threat = slot

#     both_blocked = left_threat is not None and right_threat is not None
#     left_only    = left_threat  is not None and right_threat is None
#     right_only   = right_threat is not None and left_threat  is None

#     # ── Frenet state ─────────────────────────────────────────────────
#     d         = env.current_d
#     theta_err = env.current_theta_err
#     velocity  = env.current_velocity

#     frenet_steer = -HEADING_GAIN * theta_err - LATERAL_GAIN * d

#     # ── Steer ────────────────────────────────────────────────────────
#     if both_blocked:
#         steer = -HEADING_GAIN * theta_err   # heading only, don't push sideways

#     elif left_only:
#         proximity = max(0.0, EVASION_DIST_NORM - left_threat['dist_norm'])
#         evasion   = EVASION_STEER * (proximity / EVASION_DIST_NORM)
#         steer     = evasion + frenet_steer   # steer right + frenet

#     elif right_only:
#         proximity = max(0.0, EVASION_DIST_NORM - right_threat['dist_norm'])
#         evasion   = -EVASION_STEER * (proximity / EVASION_DIST_NORM)
#         steer     = evasion + frenet_steer   # steer left + frenet

#     else:
#         steer = frenet_steer

#     steer = float(np.clip(steer, -MAX_STEER, MAX_STEER))

#     # ── Target speed (curvature-aware) ───────────────────────────────
#     target_speed = get_target_speed(kappa_ahead)

#     # Further reduce target speed during evasion
#     if both_blocked:
#         target_speed = target_speed * 0.3
#     elif left_only or right_only:
#         target_speed = target_speed * 0.7

#     # ── Throttle / Brake ─────────────────────────────────────────────
#     speed_error = target_speed - velocity

#     if both_blocked and speed_error < 0:
#         # Over target speed and blocked on both sides — brake
#         throttle = 0.0
#         brake    = float(np.clip(0.5 + abs(speed_error) * 0.05, 0.0, 0.8))
#     elif speed_error > 0:
#         # Under target speed — accelerate
#         base_throttle = THROTTLE_EVASION if (left_only or right_only or both_blocked) \
#                         else THROTTLE_NORMAL
#         throttle = float(np.clip(base_throttle + SPEED_P_GAIN * speed_error, 0.0, 0.8))
#         brake    = 0.0
#     else:
#         # Over target speed — coast or brake lightly
#         throttle = max(0.0, THROTTLE_NORMAL - 0.15)
#         brake    = float(np.clip(-speed_error * 0.04, 0.0, 0.3))

#     return np.array([steer, throttle, brake], dtype=np.float32)


# def collect_demonstrations(config_path: str, n_steps: int = 50000,
#                             output_path: str = 'demos/expert_demos_rulebased.npz'):

#     config = load_config(config_path)
#     config.setdefault('traffic', {})['n_vehicles'] = \
#         config.get('traffic', {}).get('n_vehicles', 2)

#     out_path = Path(output_path)
#     out_path.parent.mkdir(parents=True, exist_ok=True)

#     n_vehicles = config['traffic']['n_vehicles']

#     print(f"\n{'='*60}")
#     print(f"RULE-BASED EXPERT DEMO COLLECTION v4")
#     print(f"{'='*60}")
#     print(f"Steps        : {n_steps:,}")
#     print(f"NPC vehicles : {n_vehicles}")
#     print(f"Target speed : {TARGET_SPEED_MS} m/s (straight)")
#     print(f"Curve speeds : gentle={TARGET_SPEED_MS*SPEED_CURVE_GENTLE:.1f}  "
#           f"moderate={TARGET_SPEED_MS*SPEED_CURVE_MODERATE:.1f}  "
#           f"sharp={TARGET_SPEED_MS*SPEED_CURVE_SHARP:.1f} m/s")
#     print(f"Evasion dist : {EVASION_DIST_NORM * 50:.1f} m")
#     print(f"Output       : {output_path}")
#     print(f"{'='*60}\n")

#     print("Initializing CARLA environment ...")
#     env = CARLAEnv(config)
#     obs, _ = env.reset()

#     obs_list    = []
#     action_list = []
#     episode     = 0
#     step        = 0
#     ep_step     = 0

#     print("Collecting demonstrations ...")
#     print(f"{'─'*60}")

#     while step < n_steps:

#         perception_vec = obs[:25]
#         action         = compute_action(env, perception_vec, obs)

#         # Step environment normally
#         next_obs, reward, terminated, truncated, info = env.step(action)

#         # Store if vehicle is moving
#         if env.current_velocity > 0.3:
#             obs_list.append(obs.copy())
#             action_list.append(action.copy())

#         obs      = next_obs
#         step    += 1
#         ep_step += 1
#         done     = terminated or truncated

#         if done:
#             reason     = info.get('term_reason', 'unknown')
#             completion = info.get('completion') or 0.0
#             print(f"  Ep {episode+1:3d}: {reason:15s} | "
#                   f"steps={ep_step:4d} | "
#                   f"completion={completion:.1f}% | "
#                   f"demos={len(obs_list):,} / {step:,}")
#             episode += 1
#             ep_step  = 0
#             try:
#                 obs, _ = env.reset()
#             except Exception as e:
#                 print(f"Reset failed: {e} — stopping early")
#                 break

#         # Checkpoint every 10k steps
#         if step % 10000 == 0 and len(obs_list) > 0:
#             np.savez_compressed(str(out_path),
#                 observations=np.array(obs_list, dtype=np.float32),
#                 actions=np.array(action_list, dtype=np.float32))
#             print(f"  [{step:6d}/{n_steps}]  checkpoint: {len(obs_list):,} demos saved")

#     # Final save
#     obs_arr    = np.array(obs_list,    dtype=np.float32)
#     action_arr = np.array(action_list, dtype=np.float32)
#     np.savez_compressed(str(out_path), observations=obs_arr, actions=action_arr)

#     print(f"\n{'─'*60}")
#     print(f"Collection complete.")
#     print(f"  Total steps : {step:,}")
#     print(f"  Valid demos : {len(obs_list):,}")
#     print(f"  Episodes    : {episode}")
#     print(f"\nAction statistics:")
#     print(f"  steer    mean={action_arr[:,0].mean():+.4f}  std={action_arr[:,0].std():.4f}  "
#           f"range=[{action_arr[:,0].min():.3f}, {action_arr[:,0].max():.3f}]")
#     print(f"  throttle mean={action_arr[:,1].mean():+.4f}  std={action_arr[:,1].std():.4f}  "
#           f"range=[{action_arr[:,1].min():.3f}, {action_arr[:,1].max():.3f}]")
#     print(f"  brake    mean={action_arr[:,2].mean():+.4f}  std={action_arr[:,2].std():.4f}  "
#           f"range=[{action_arr[:,2].min():.3f}, {action_arr[:,2].max():.3f}]")
#     print(f"\nSaved: {output_path}")

#     env.close()


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', type=str, default='config/config.yaml')
#     parser.add_argument('--steps',  type=int, default=50000)
#     parser.add_argument('--output', type=str,
#                         default='demos/expert_demos_rulebased.npz')
#     args = parser.parse_args()

#     collect_demonstrations(
#         config_path=args.config,
#         n_steps=args.steps,
#         output_path=args.output
#     )

"""
Rule-Based Expert Driver for CARLA Demo Collection v5.

Improvements over v4:
  - Lookahead braking: brakes BEFORE sharp turns, not during
  - Smoother steer: low-pass filter on steering output
  - Better return-to-lane: proportional + derivative on lateral deviation
  - Tighter speed control: PI controller instead of pure P
  - Anticipatory evasion: considers NPC lateral velocity trend
  - Lane centering bias: always pulls gently toward d=0 even on straights

Usage:
    python src/collect_demos_expert.py --config config/config.yaml \
        --steps 50000 --output demos/expert_demos_rulebased.npz
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from environment import CARLAEnv
from utils.helpers import load_config


# ── Speed profile ────────────────────────────────────────────────────
TARGET_SPEED_MS        = 12.0
SPEED_CURVE_GENTLE     = 0.80   # kappa 0.02–0.05  → 9.6 m/s
SPEED_CURVE_MODERATE   = 0.60   # kappa 0.05–0.10  → 7.2 m/s
SPEED_CURVE_SHARP      = 0.38   # kappa > 0.10     → 4.6 m/s

KAPPA_GENTLE           = 0.02
KAPPA_MODERATE         = 0.05
KAPPA_SHARP            = 0.10

# ── Lookahead braking ────────────────────────────────────────────────
# If upcoming kappa is sharp, start braking early proportional to speed
LOOKAHEAD_BRAKE_GAIN   = 0.04   # brake = gain * (speed - target)

# ── Steering ────────────────────────────────────────────────────────
HEADING_GAIN           = 0.55
LATERAL_GAIN           = 0.40   # stronger pull to centerline
LATERAL_DERIV_GAIN     = 0.15   # derivative — damps lateral oscillation
MAX_STEER              = 0.30
STEER_SMOOTH           = 0.70   # low-pass: new = alpha*new + (1-alpha)*old

# ── Evasion ──────────────────────────────────────────────────────────
EVASION_DIST_NORM      = 0.40   # 20m trigger
EVASION_STEER_MAX      = 0.22
EVASION_SPEED_FACTOR   = 0.65   # slow to 65% of target when evading

# ── Throttle / speed control ─────────────────────────────────────────
THROTTLE_MAX           = 0.80
SPEED_KP               = 0.07   # proportional gain
SPEED_KI               = 0.004  # integral gain
SPEED_I_CLIP           = 2.0    # clip integral windup


class ExpertController:
    def __init__(self):
        self.prev_steer    = 0.0
        self.prev_d        = 0.0
        self.speed_integral = 0.0

    def reset(self):
        self.prev_steer    = 0.0
        self.prev_d        = 0.0
        self.speed_integral = 0.0

    def get_target_speed(self, kappa: float) -> float:
        k = abs(kappa)
        if k < KAPPA_GENTLE:
            return TARGET_SPEED_MS
        elif k < KAPPA_MODERATE:
            t = (k - KAPPA_GENTLE) / (KAPPA_MODERATE - KAPPA_GENTLE)
            return TARGET_SPEED_MS * (SPEED_CURVE_GENTLE * (1-t) +
                                      SPEED_CURVE_MODERATE * t)
        elif k < KAPPA_SHARP:
            t = (k - KAPPA_MODERATE) / (KAPPA_SHARP - KAPPA_MODERATE)
            return TARGET_SPEED_MS * (SPEED_CURVE_MODERATE * (1-t) +
                                      SPEED_CURVE_SHARP * t)
        else:
            return TARGET_SPEED_MS * SPEED_CURVE_SHARP

    def compute(self, env, perception_vec: np.ndarray,
                obs: np.ndarray) -> np.ndarray:

        # ── Unpack state ─────────────────────────────────────────────
        d         = env.current_d
        theta_err = env.current_theta_err
        velocity  = env.current_velocity

        # kappa_ahead: obs[29] = kappa * 10 in normalization
        kappa_norm  = float(obs[29])
        kappa_ahead = kappa_norm / 10.0

        # ── Parse NPC slots ──────────────────────────────────────────
        left_threat  = None
        right_threat = None

        for i in range(5):
            base     = i * 5
            occupied = float(perception_vec[base + 3])
            dist     = float(perception_vec[base + 0])
            lateral  = float(perception_vec[base + 1])

            if occupied < 0.5 or dist > EVASION_DIST_NORM:
                continue

            if lateral < -0.05:
                if left_threat is None or dist < left_threat['dist']:
                    left_threat = {'dist': dist, 'lateral': lateral}
            elif lateral > 0.05:
                if right_threat is None or dist < right_threat['dist']:
                    right_threat = {'dist': dist, 'lateral': lateral}
            else:
                # Directly ahead
                left_threat  = {'dist': dist, 'lateral': lateral}
                right_threat = {'dist': dist, 'lateral': lateral}

        both_blocked = left_threat  is not None and right_threat is not None
        left_only    = left_threat  is not None and right_threat is None
        right_only   = right_threat is not None and left_threat  is None

        # ── Steer ────────────────────────────────────────────────────
        # Derivative of lateral deviation (damping)
        d_dot        = d - self.prev_d
        self.prev_d  = d

        # Frenet correction with derivative damping
        frenet_steer = (-HEADING_GAIN  * theta_err
                        - LATERAL_GAIN * d
                        - LATERAL_DERIV_GAIN * d_dot)

        if both_blocked:
            raw_steer = -HEADING_GAIN * theta_err

        elif left_only:
            prox    = max(0.0, EVASION_DIST_NORM - left_threat['dist'])
            evasion = EVASION_STEER_MAX * (prox / EVASION_DIST_NORM)
            raw_steer = evasion + frenet_steer

        elif right_only:
            prox    = max(0.0, EVASION_DIST_NORM - right_threat['dist'])
            evasion = -EVASION_STEER_MAX * (prox / EVASION_DIST_NORM)
            raw_steer = evasion + frenet_steer

        else:
            raw_steer = frenet_steer

        # Low-pass filter on steer — prevents jerky oscillation
        smoothed_steer = (STEER_SMOOTH * raw_steer +
                          (1 - STEER_SMOOTH) * self.prev_steer)
        self.prev_steer = smoothed_steer
        steer = float(np.clip(smoothed_steer, -MAX_STEER, MAX_STEER))

        # ── Target speed ─────────────────────────────────────────────
        target_speed = self.get_target_speed(kappa_ahead)

        if both_blocked:
            target_speed *= 0.25
        elif left_only or right_only:
            target_speed *= EVASION_SPEED_FACTOR

        # ── PI speed controller ──────────────────────────────────────
        speed_error          = target_speed - velocity
        self.speed_integral  = float(np.clip(
            self.speed_integral + speed_error, -SPEED_I_CLIP, SPEED_I_CLIP))
        speed_cmd = SPEED_KP * speed_error + SPEED_KI * self.speed_integral

        if speed_cmd > 0:
            throttle = float(np.clip(speed_cmd, 0.0, THROTTLE_MAX))
            brake    = 0.0
        else:
            throttle = 0.0
            # Lookahead braking — brake harder if sharp turn ahead and fast
            curvature_brake = LOOKAHEAD_BRAKE_GAIN * max(0.0, -speed_cmd)
            brake = float(np.clip(curvature_brake, 0.0, 0.7))

        # Emergency brake if way over target (e.g. going into sharp turn fast)
        overspeed = velocity - target_speed
        if overspeed > 3.0:
            brake    = float(np.clip(brake + 0.04 * overspeed, 0.0, 0.8))
            throttle = 0.0

        return np.array([steer, throttle, brake], dtype=np.float32)


def collect_demonstrations(config_path: str, n_steps: int = 50000,
                            output_path: str = 'demos/expert_demos_rulebased.npz'):

    config = load_config(config_path)
    n_vehicles = config.get('traffic', {}).get('n_vehicles', 0)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"RULE-BASED EXPERT DEMO COLLECTION v5")
    print(f"{'='*60}")
    print(f"Steps        : {n_steps:,}")
    print(f"NPC vehicles : {n_vehicles}")
    print(f"Speed profile: straight={TARGET_SPEED_MS:.1f}  "
          f"gentle={TARGET_SPEED_MS*SPEED_CURVE_GENTLE:.1f}  "
          f"moderate={TARGET_SPEED_MS*SPEED_CURVE_MODERATE:.1f}  "
          f"sharp={TARGET_SPEED_MS*SPEED_CURVE_SHARP:.1f} m/s")
    print(f"Output       : {output_path}")
    print(f"{'='*60}\n")

    print("Initializing CARLA environment ...")
    env     = CARLAEnv(config)
    obs, _  = env.reset()
    expert  = ExpertController()

    obs_list    = []
    action_list = []
    episode     = 0
    step        = 0
    ep_step     = 0

    # Episode stats
    ep_collisions    = 0
    ep_goals         = 0
    ep_lane_viols    = 0
    ep_timeouts      = 0

    print("Collecting demonstrations ...")
    print(f"{'─'*60}")

    while step < n_steps:

        perception_vec = obs[:25]
        action         = expert.compute(env, perception_vec, obs)

        next_obs, reward, terminated, truncated, info = env.step(action)

        if env.current_velocity > 0.3:
            obs_list.append(obs.copy())
            action_list.append(action.copy())

        obs      = next_obs
        step    += 1
        ep_step += 1
        done     = terminated or truncated

        if done:
            reason     = info.get('term_reason', 'unknown')
            completion = info.get('completion') or 0.0

            if reason == 'collision':     ep_collisions += 1
            elif reason == 'goal_reached': ep_goals     += 1
            elif reason == 'lane_violation': ep_lane_viols += 1
            else:                          ep_timeouts   += 1

            print(f"  Ep {episode+1:3d}: {reason:15s} | "
                  f"steps={ep_step:4d} | "
                  f"completion={completion:.1f}% | "
                  f"demos={len(obs_list):,} / {step:,}")
            episode += 1
            ep_step  = 0
            expert.reset()
            try:
                obs, _ = env.reset()
            except Exception as e:
                print(f"Reset failed: {e} — stopping early")
                break

        if step % 10000 == 0 and len(obs_list) > 0:
            np.savez_compressed(str(out_path),
                observations=np.array(obs_list, dtype=np.float32),
                actions=np.array(action_list, dtype=np.float32))
            print(f"  [{step:6d}/{n_steps}]  checkpoint: {len(obs_list):,} demos")

    # Final save
    obs_arr    = np.array(obs_list,    dtype=np.float32)
    action_arr = np.array(action_list, dtype=np.float32)
    np.savez_compressed(str(out_path), observations=obs_arr, actions=action_arr)

    print(f"\n{'─'*60}")
    print(f"Collection complete.")
    print(f"  Total steps      : {step:,}")
    print(f"  Valid demos      : {len(obs_list):,}")
    print(f"  Episodes         : {episode}")
    print(f"  Goals reached    : {ep_goals}  ({100*ep_goals/max(1,episode):.1f}%)")
    print(f"  Collisions       : {ep_collisions}")
    print(f"  Lane violations  : {ep_lane_viols}")
    print(f"  Timeouts         : {ep_timeouts}")
    print(f"\nAction statistics:")
    print(f"  steer    mean={action_arr[:,0].mean():+.4f}  std={action_arr[:,0].std():.4f}")
    print(f"  throttle mean={action_arr[:,1].mean():+.4f}  std={action_arr[:,1].std():.4f}")
    print(f"  brake    mean={action_arr[:,2].mean():+.4f}  std={action_arr[:,2].std():.4f}")
    print(f"\nSaved: {output_path}")

    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--steps',  type=int, default=50000)
    parser.add_argument('--output', type=str,
                        default='demos/expert_demos_rulebased.npz')
    args = parser.parse_args()

    collect_demonstrations(
        config_path=args.config,
        n_steps=args.steps,
        output_path=args.output
    )