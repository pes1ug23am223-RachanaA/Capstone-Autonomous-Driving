"""
CARLA Gymnasium Environment
Energy-optimal autonomous driving with PPO.

Fixes applied:
  1. Hand brake released explicitly at end of reset() so vehicle can move.
  2. Double collision penalty removed — collision_penalty now only fires as
     terminal reward, not also inside _compute_reward.
  3. debug_spawn_state rewritten to use env.step() properly (no commented-out code).
  4. Collision flag reset moved to after both reward and termination reads.
  5. Lane violation termination restored.
  6. Spawn yaw alignment threshold lowered to 15°.
  7. Frenet s no longer hard-clamped to prev_s.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import carla
import math
from typing import Dict, List, Tuple, Optional
import cv2
import time

from .route_planner import RoutePlanner
from .physics_model import VehiclePhysicsModel, MAX_LONGITUDINAL_ACCEL, MAX_POWER_WATTS
from .yolo_perception import YOLOPerception, PERCEPTION_DIM

_MAX_ENERGY_PER_STEP = MAX_POWER_WATTS * 0.05   # J — hard cap per step
_STILL_GRACE_STEPS   = 10                        # steps before still_penalty fires


class CARLAEnv(gym.Env):

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, config: Dict):
        super().__init__()

        self.config      = config
        self.global_step = 0

        self.client           = None
        self.world            = None
        self.map              = None
        self.vehicle          = None
        self.camera_sensor    = None
        self.collision_sensor = None
        self._npc_list: List  = []

        self.route_planner  = None
        self.start_location = None
        self.goal_location  = None

        self.current_stage      = -1
        self.current_route_pair = None

        self.physics_model = VehiclePhysicsModel(config['vehicle'])
        self.physics_model.set_timestep(config['carla']['delta_seconds'])
        self.dt = config['carla']['delta_seconds']

        self.latest_frame = None
        self.perception   = YOLOPerception(config)

        self._define_spaces()
        self._connect_to_carla()

    # ================================================================
    # Spaces
    # ================================================================

    def _define_spaces(self):
        steering_limit = float(self.config.get('action', {}).get('steering_limit', 0.3))
        self.action_space = spaces.Box(
            low=np.array( [-steering_limit, 0.0, 0.0], dtype=np.float32),
            high=np.array([ steering_limit, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        total_dim = PERCEPTION_DIM + 6   # 25 YOLO + 6 scalar = 31
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(total_dim,), dtype=np.float32
        )

    # ================================================================
    # Sensors
    # ================================================================

    def _setup_sensors(self):
        bpl    = self.world.get_blueprint_library()
        cam_bp = bpl.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(self.config['sensors']['camera']['width']))
        cam_bp.set_attribute('image_size_y', str(self.config['sensors']['camera']['height']))
        cam_bp.set_attribute('fov',          str(self.config['sensors']['camera']['fov']))
        cam_tf = carla.Transform(carla.Location(
            x=self.config['sensors']['camera']['x'],
            z=self.config['sensors']['camera']['z']
        ))
        self.camera_sensor = self.world.spawn_actor(cam_bp, cam_tf, attach_to=self.vehicle)
        self.camera_sensor.listen(self._on_camera_update)

        col_bp = bpl.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            col_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(self._on_collision)

    def _on_camera_update(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        self.latest_frame = array[:, :, :3][:, :, ::-1].copy()

    def _on_collision(self, event):
        self.collision_occurred = True

    # ================================================================
    # NPC Traffic (Phase 2)
    # ================================================================

    def _spawn_npcs(self, n_vehicles: int):
        if n_vehicles <= 0:
            return
        bpl          = self.world.get_blueprint_library()
        vehicle_bps  = bpl.filter('vehicle.*')
        spawn_points = self.map.get_spawn_points()

        agent_spawn_idx = self.current_route_pair[0] if self.current_route_pair else -1
        candidates = [p for i, p in enumerate(spawn_points) if i != agent_spawn_idx]
        np.random.shuffle(candidates)

        spawned = 0
        for sp in candidates:
            bp  = np.random.choice(vehicle_bps)
            npc = self.world.try_spawn_actor(bp, sp)
            if npc is not None:
                npc.set_autopilot(True)
                self._npc_list.append(npc)
                spawned += 1
            if spawned >= n_vehicles:
                break
        print(f"  Spawned {spawned}/{n_vehicles} NPC vehicles.")

    def _destroy_npcs(self):
        for npc in self._npc_list:
            try:
                if npc.is_alive:
                    npc.destroy()
            except Exception:
                pass
        self._npc_list = []

    # ================================================================
    # CARLA Connection
    # ================================================================

    def _connect_to_carla(self):
        self.client = carla.Client(
            self.config['carla']['host'],
            self.config['carla']['port']
        )
        self.client.set_timeout(self.config['carla']['timeout'])
        self.world = self.client.get_world()

        settings = self.world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = self.dt
        self.world.apply_settings(settings)

        self.map           = self.world.get_map()
        self.route_planner = RoutePlanner(self.map)

        try:
            curriculum_cfg = self.config.get('curriculum', {})
            if curriculum_cfg.get('auto_generate', False):
                self._generate_curriculum_from_map()
        except Exception:
            pass

    def _generate_curriculum_from_map(self):
        spawn_points = self.map.get_spawn_points()
        if not spawn_points:
            print("Warning: no spawn points — cannot auto-generate curriculum.")
            return

        cfg        = self.config
        curriculum = cfg.setdefault('curriculum', {})
        curriculum['steps_per_stage'] = 50000

        total_timesteps = int(cfg.get('training', {}).get('total_timesteps', 5_000_000))
        num_stages      = max(1, int(np.ceil(total_timesteps / curriculum['steps_per_stage'])))
        N               = len(spawn_points)

        stages = []
        for i in range(num_stages):
            spawn_idx = (i * 3) % N
            dest_idx  = (i * 3 + 7) % N
            if spawn_idx == dest_idx:
                dest_idx = (dest_idx + 1) % N
            stages.append({
                'spawn_idx': int(spawn_idx),
                'dest_idx':  int(dest_idx),
                'note':      f'auto stage {i}'
            })

        curriculum['stages'] = stages
        print(f"Auto-generated {len(stages)} curriculum stages.")

    # ================================================================
    # Curriculum
    # ================================================================

    def _select_curriculum_stage(self) -> bool:
        curriculum      = self.config.get('curriculum', {})
        stages          = curriculum.get('stages', [])
        steps_per_stage = int(curriculum.get('steps_per_stage', 1_000_000))

        if not stages:
            raise RuntimeError(
                "No curriculum stages defined. Add 'curriculum.stages' to config.yaml."
            )

        stage_idx = min(self.global_step // steps_per_stage, len(stages) - 1)
        if stage_idx == self.current_stage:
            return False

        stage = stages[stage_idx]
        self.current_stage      = stage_idx
        self.current_route_pair = (int(stage['spawn_idx']), int(stage['dest_idx']))

        spawn_points     = self.map.get_spawn_points()
        spawn_idx, dest_idx = self.current_route_pair
        dist = spawn_points[spawn_idx].location.distance(spawn_points[dest_idx].location)

        print(f"\n{'='*60}")
        print(f"  CURRICULUM STAGE {stage_idx}  (step {self.global_step:,})")
        print(f"  spawn_idx={spawn_idx}  →  dest_idx={dest_idx}")
        print(f"  Straight-line distance: {dist:.1f} m")
        print(f"{'='*60}\n")
        return True

    # ================================================================
    # Spawn helpers
    # ================================================================

    def _clear_spawn_point(self, spawn_transform, radius=5.0):
        spawn_loc = spawn_transform.location
        for v in self.world.get_actors().filter('vehicle.*'):
            if v.id == getattr(self.vehicle, 'id', None):
                continue
            if spawn_loc.distance(v.get_location()) < radius:
                try:
                    v.destroy()
                    self.world.tick()
                except Exception:
                    pass

    # def _align_vehicle_to_route(self):
    #     """
    #     Correct vehicle yaw to match the route direction.
    #     Threshold is 15° to catch even small misalignments.
    #     """
    #     wps = self.route_planner.route_waypoints
    #     if not wps or len(wps) < 2:
    #         return

    #     wp0 = wps[0]
    #     wp1 = wps[min(3, len(wps) - 1)]

    #     route_yaw_rad = math.atan2(
    #         wp1.transform.location.y - wp0.transform.location.y,
    #         wp1.transform.location.x - wp0.transform.location.x
    #     )
    #     route_yaw_deg = math.degrees(route_yaw_rad)

    #     current_tf  = self.vehicle.get_transform()
    #     vehicle_yaw = current_tf.rotation.yaw

    #     yaw_diff = ((route_yaw_deg - vehicle_yaw + 180) % 360) - 180

    #     if abs(yaw_diff) > 15.0:
    #         print(f"  Aligning spawn yaw: {vehicle_yaw:.1f}° → {route_yaw_deg:.1f}° "
    #               f"(diff was {yaw_diff:.1f}°)")
    #         current_tf.rotation.yaw = route_yaw_deg
    #         self.vehicle.set_transform(current_tf)
    #         for _ in range(5):
    #             self.world.tick()
    def _align_vehicle_to_route(self):
        """
        Only correct near-180° reversals — i.e. vehicle is pointing
        completely backwards relative to route start.
        Small misalignments are intentional (road curves) — don't touch them.
        """
        wps = self.route_planner.route_waypoints
        if not wps or len(wps) < 2:
            return

        wp0 = wps[0]
        wp1 = wps[min(3, len(wps) - 1)]

        route_yaw_rad = math.atan2(
            wp1.transform.location.y - wp0.transform.location.y,
            wp1.transform.location.x - wp0.transform.location.x
        )
        route_yaw_deg = math.degrees(route_yaw_rad)

        current_tf  = self.vehicle.get_transform()
        vehicle_yaw = current_tf.rotation.yaw
        yaw_diff    = ((route_yaw_deg - vehicle_yaw + 180) % 360) - 180

        if abs(yaw_diff) > 90.0:   # only fix near-reversals, not small misalignments
            print(f"  Aligning spawn yaw: {vehicle_yaw:.1f}° → {route_yaw_deg:.1f}° "
                f"(diff was {yaw_diff:.1f}°)")
            current_tf.rotation.yaw = route_yaw_deg
            self.vehicle.set_transform(current_tf)
            for _ in range(5):
                self.world.tick()
                
    def _spawn_vehicle(self) -> bool:
        bpl        = self.world.get_blueprint_library()
        vehicle_bp = bpl.filter(self.config['vehicle']['blueprint'])[0]

        spawn_points = self.map.get_spawn_points()
        if not spawn_points:
            print("ERROR: No spawn points available.")
            return False

        self._select_curriculum_stage()
        spawn_idx, dest_idx = self.current_route_pair
        spawn_transform     = spawn_points[spawn_idx]
        goal_transform      = spawn_points[dest_idx]
        self.start_location = spawn_transform.location
        self.goal_location  = goal_transform.location

        self._clear_spawn_point(spawn_transform)

        self.vehicle = None
        for attempt in range(5):
            self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_transform)
            if self.vehicle is not None:
                break
            print(f"  Spawn attempt {attempt + 1}/5 failed, retrying...")
            time.sleep(0.1)
            self.world.tick()
            if attempt > 0:
                self._clear_spawn_point(spawn_transform, radius=10.0)

        if self.vehicle is None:
            print(f"ERROR: Failed to spawn vehicle at index {spawn_idx}")
            return False

        # Explicitly release hand brake and keep vehicle stationary
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=0.0, steer=0.0, brake=0.0,
            hand_brake=False, manual_gear_shift=False
        ))
        for _ in range(20):
            self.world.tick()

        success = self.route_planner.plan_route(self.start_location, self.goal_location)
        if not success:
            print(f"ERROR: Route planning failed from {spawn_idx} to {dest_idx}")
            self.vehicle.destroy()
            self.vehicle = None
            return False

        self._align_vehicle_to_route()

        route_length  = self.route_planner.total_length
        straight_dist = spawn_transform.location.distance(goal_transform.location)
        print(f"Spawned: stage {self.current_stage} | "
              f"spawn {spawn_idx} → dest {dest_idx} | "
              f"straight {straight_dist:.1f} m | route {route_length:.1f} m")
        return True

    # ================================================================
    # Reset
    # ================================================================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._cleanup()

        success = False
        for attempt in range(10):
            print(f"Reset attempt {attempt + 1}/10 ...")
            success = self._spawn_vehicle()
            if success:
                break
            time.sleep(0.2)
            self.world.tick()

        if not success:
            raise RuntimeError("Failed to spawn vehicle after 10 attempts.")

        self._setup_sensors()

        n_npcs = int(self.config.get('traffic', {}).get('n_vehicles', 0))
        self._spawn_npcs(n_npcs)

        self.current_s            = 0.0
        self.prev_s               = 0.0
        self.current_d            = 0.0
        self.current_theta_err    = 0.0
        self.current_velocity     = 0.0
        self.current_acceleration = 0.0
        self.prev_acceleration    = 0.0

        self.episode_step       = 0
        self.episode_return     = 0.0
        self.collision_occurred = False
        self.lane_violation     = False
        self.energy_consumed    = 0.0
        self.distance_traveled  = 0.0

        self.physics_model.reset()
        self.latest_frame = None
        self.perception.reset()

        # FIX: explicitly release hand brake here so the vehicle is ready to move.
        # CARLA default VehicleControl has hand_brake=True; without this the vehicle
        # will not respond to throttle on the first several steps.
        # self.vehicle.apply_control(carla.VehicleControl(
        #     throttle=0.0, steer=0.0, brake=0.0,
        #     hand_brake=False, manual_gear_shift=False
        # ))
        # for _ in range(5):
        #     self.world.tick()

        # obs = self._get_observation()
        # return obs, {}
        # Warm up drivetrain — forces automatic transmission to engage
        for _ in range(20):
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=0.5, steer=0.0, brake=0.0,
                hand_brake=False, manual_gear_shift=False
            ))
            self.world.tick()

        # Brake back to standstill so episode starts from rest
        for _ in range(10):
            self.vehicle.apply_control(carla.VehicleControl(
                throttle=0.0, steer=0.0, brake=1.0,
                hand_brake=False, manual_gear_shift=False
            ))
            self.world.tick()

        # Release everything — vehicle is now ready to respond immediately
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=0.0, steer=0.0, brake=0.0,
            hand_brake=False, manual_gear_shift=False
        ))
        for _ in range(5):
            self.world.tick()

        obs = self._get_observation()
        return obs, {}

    # ================================================================
    # Step
    # ================================================================

    def step(self, action):
        steering, throttle, brake = action

        steering = float(np.clip(steering, self.action_space.low[0],  self.action_space.high[0]))
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake    = float(np.clip(brake,    0.0, 1.0))

        control = carla.VehicleControl(
            steer=steering,
            throttle=throttle,
            brake=brake,
            hand_brake=False,
            manual_gear_shift=False
        )
        self.vehicle.apply_control(control)
        self.world.tick()
        self._update_state()

        # Read collision flag before reward and termination, reset it after both.
        collision_this_step = self.collision_occurred

        reward, components               = self._compute_reward(action, collision_this_step)
        terminated, truncated, term_info = self._check_termination(collision_this_step)
        total_reward                     = reward + term_info.get('term_reward', 0.0)

        # Reset collision flag now that both reward and termination have consumed it.
        self.collision_occurred = False

        obs = self._get_observation()

        self.episode_step   += 1
        self.episode_return += total_reward
        self.global_step    += 1

        info = {}
        info.update(components)
        info.update(term_info)
        return obs, total_reward, terminated, truncated, info

    def _update_state(self):
        transform = self.vehicle.get_transform()
        velocity  = self.vehicle.get_velocity()
        location  = transform.location

        vehicle_yaw_rad = math.radians(transform.rotation.yaw)

        self.prev_s = self.current_s
        self.current_s, self.current_d, _, self.current_theta_err = \
            self.route_planner.project_to_frenet(
                location, velocity, self.prev_s, vehicle_yaw_rad
            )

        prev_velocity         = self.current_velocity
        self.current_velocity = math.sqrt(
            velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2
        )

        longitudinal_accel = (self.current_velocity - prev_velocity) / self.dt
        longitudinal_accel = float(np.clip(
            longitudinal_accel, -MAX_LONGITUDINAL_ACCEL, MAX_LONGITUDINAL_ACCEL
        ))
        self.prev_acceleration    = self.current_acceleration
        self.current_acceleration = longitudinal_accel

        ds = self.current_s - self.prev_s
        self.distance_traveled += max(0.0, ds)

    # ================================================================
    # Observation
    # ================================================================

    def _get_observation(self) -> np.ndarray:
        perception_vec = self.perception.process_frame_async(self.latest_frame, dt=self.dt)

        kappa_ahead = self.route_planner.get_upcoming_curvature(self.current_s)
        d_goal      = self.route_planner.get_distance_to_goal(self.current_s)

        scalar_state = np.array([
            self.current_velocity,
            self.current_s,
            self.current_d,
            self.current_theta_err,
            kappa_ahead,
            d_goal
        ], dtype=np.float32)

        if self.config['state']['normalize']:
            scalar_state = self._normalize_scalar_state(scalar_state)

        return np.concatenate([perception_vec, scalar_state], axis=0).astype(np.float32)

    def _normalize_scalar_state(self, state: np.ndarray) -> np.ndarray:
        n    = state.copy()
        n[0] /= 30.0      # velocity (max ~30 m/s)
        n[1] /= 1000.0    # s (route length in metres)
        n[2] /= 5.0       # d (lateral deviation)
        n[3] /= math.pi   # theta_err
        n[4] *= 10.0      # kappa (small values, scale up)
        n[5] /= 1000.0    # d_goal
        return n

    # ================================================================
    # Reward
    # ================================================================

    def _compute_reward(self, action: np.ndarray,
                        collision_this_step: bool) -> Tuple[float, Dict]:
        cfg = self.config['reward']

        ds         = self.current_s - self.prev_s
        r_progress = cfg['alpha_progress'] * ds

        lane_ok = max(0.0, 1.0 - abs(self.current_d) /
                      self.config['safety']['max_lateral_deviation'])
        r_speed = cfg['beta_speed'] * self.current_velocity * lane_ok

        theta_road = self.route_planner.get_road_gradient(self.vehicle.get_location())
        power, _   = self.physics_model.compute_power(
            self.current_velocity, self.current_acceleration, theta_road
        )

        energy_this_step = min(max(0.0, power) * self.dt, _MAX_ENERGY_PER_STEP)
        r_energy         = -cfg['lambda_energy'] * energy_this_step
        self.energy_consumed += energy_this_step

        r_lateral = -cfg['lambda_lateral'] * (self.current_d ** 2)
        r_heading = -cfg['lambda_heading'] * (self.current_theta_err ** 2)

        _, throttle, brake = action
        r_brake = -cfg['lambda_brake'] * brake

        delta_accel = self.current_acceleration - self.prev_acceleration
        r_jerk      = -cfg['lambda_jerk'] * (delta_accel ** 2)

        r_still = 0.0                                  # Was ds < cfg['still_threshold_ds'] before 
        if self.episode_step >= _STILL_GRACE_STEPS and self.current_velocity < 0.5:
            r_still = cfg['still_penalty']

        simultaneous_penalty = 0.0
        if throttle > 0.05 and brake > 0.05:
            simultaneous_penalty = -cfg.get('lambda_simultaneous', 2.0) * min(throttle, brake)

        v_target    = self.config['safety'].get('target_speed', 14.0)
        overspeed   = max(0.0, self.current_velocity - v_target)
        r_speed_cap = -cfg.get('lambda_speed_cap', 0.5) * (overspeed ** 2)

        # FIX: collision penalty is ONLY applied as a terminal reward in
        # _check_termination. Removed it here to prevent double-counting (-400).
        # r_collision was previously added here AND in term_reward.

        r_lane = 0.0
        if abs(self.current_d) > self.config['safety']['max_lateral_deviation']:
            r_lane = -cfg.get('lambda_lane_violation', 30.0) * (
                abs(self.current_d) - self.config['safety']['max_lateral_deviation']
            )

        reward = (r_progress + r_speed + r_energy + r_lateral +
                  r_heading + r_brake + r_jerk + r_still +
                  simultaneous_penalty + r_speed_cap + r_lane)

        components = {
            'r_progress':           r_progress,
            'r_speed':              r_speed,
            'r_energy':             r_energy,
            'r_lateral':            r_lateral,
            'r_heading':            r_heading,
            'r_brake':              r_brake,
            'r_jerk':               r_jerk,
            'r_still':              r_still,
            'simultaneous_penalty': simultaneous_penalty,
            'r_speed_cap':          r_speed_cap,
            'r_lane':               r_lane,
            'ds':                   ds,
            'power':                power,
            'delta_accel':          delta_accel,
            'energy_this_step_kJ':  energy_this_step / 1000.0,
            'speed':                self.current_velocity,
        }
        return reward, components

    # ================================================================
    # Termination
    # ================================================================

    def _check_termination(self,
                           collision_this_step: bool) -> Tuple[bool, bool, Dict]:
        cfg_safety  = self.config['safety']
        cfg_reward  = self.config['reward']
        cfg_episode = self.config['episode']

        terminated  = False
        truncated   = False
        term_reason = None
        term_reward = 0.0

        # 1. Collision — terminal reward is the full collision penalty
        if collision_this_step:
            terminated  = True
            term_reason = 'collision'
            term_reward = cfg_reward['collision_penalty']

        # 2. Lane / off-road violation
        if not terminated and abs(self.current_d) > cfg_safety['max_lateral_deviation']:
            terminated          = True
            term_reason         = 'lane_violation'
            term_reward         = -cfg_reward.get('lambda_lane_violation', 30.0) * abs(self.current_d)
            self.lane_violation = True

        # 3. Goal reached
        if not terminated and self.route_planner.is_route_complete(
                self.current_s, cfg_reward['goal_threshold']):
            terminated  = True
            term_reason = 'goal_reached'
            term_reward = cfg_reward['goal_reached_reward']

        # 4. Timeout
        if not terminated and self.episode_step >= cfg_episode['max_steps']:
            truncated   = True
            term_reason = 'timeout'
            term_reward = cfg_reward.get('timeout_penalty', 0.0)

        if terminated or truncated:
            route_length = max(1e-6, self.route_planner.total_length)
            completion   = (self.current_s / route_length) * 100.0
            print(
                f"[Episode End] reason={term_reason} | "
                f"completion={completion:.1f}% | "
                f"steps={self.episode_step} | "
                f"return={self.episode_return:.1f} | "
                f"energy={self.energy_consumed / 1000:.2f} kJ"
            )
        else:
            completion = None

        return terminated, truncated, {
            'term_reason': term_reason,
            'term_reward': term_reward,
            'completion':  completion
        }

    # ================================================================
    # Debug
    # ================================================================

    def debug_spawn_state(self):
        """
        Run after reset() to verify spawn health.
        Uses env.step() (not raw apply_control) so rewards are real.
        Checks: theta_err < 20°, velocity increases, ds > 0.
        """
        import math
        print("\n--- DEBUG SPAWN STATE ---")
        print(f"  theta_err at spawn : {math.degrees(self.current_theta_err):.1f}°  "
              f"(target < 20°)")
        print(f"  velocity at spawn  : {self.current_velocity:.3f} m/s")
        print(f"  s at spawn         : {self.current_s:.3f} m")
        print("  Running 20 steps at throttle=0.6 ...")

        for i in range(20):
            obs, r, term, trunc, info = self.step(
                np.array([0.0, 0.6, 0.0], dtype=np.float32)
            )
            print(f"    step {i+1:02d}: "
                  f"ds={info['ds']:+.4f}  "
                  f"v={self.current_velocity:.3f} m/s  "
                  f"theta_err={math.degrees(self.current_theta_err):.1f}°  "
                  f"r={r:.3f}  "
                  f"term={term}")
            if term or trunc:
                print(f"    Episode ended: {info.get('term_reason')}")
                break

        print("--- END DEBUG ---\n")

    # ================================================================
    # Info / Cleanup / Render
    # ================================================================

    def _get_info(self) -> Dict:
        return {
            'episode_step':      self.episode_step,
            'episode_return':    self.episode_return,
            's':                 self.current_s,
            'd':                 self.current_d,
            'velocity':          self.current_velocity,
            'theta_err':         self.current_theta_err,
            'energy_consumed':   self.energy_consumed,
            'distance_traveled': self.distance_traveled,
            'energy_per_km':     (self.energy_consumed /
                                  max(0.001, self.distance_traveled / 1000.0)),
            'd_goal':            self.route_planner.get_distance_to_goal(self.current_s)
        }

    def _cleanup(self):
        self._destroy_npcs()
        actors = []
        for sensor in [self.camera_sensor, self.collision_sensor]:
            if sensor is not None:
                actors.append(sensor)
        self.camera_sensor    = None
        self.collision_sensor = None

        if self.vehicle is not None:
            actors.append(self.vehicle)
            self.vehicle = None

        for actor in actors:
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception:
                pass

        if self.world is not None:
            self.world.tick()
        self.latest_frame = None

    def close(self):
        self._cleanup()
        if self.world is not None:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        print("Environment closed.")

    def render(self, mode='human'):
        if self.latest_frame is not None:
            if mode == 'human':
                cv2.imshow('CARLA Camera', self.latest_frame[:, :, ::-1])
                cv2.waitKey(1)
            elif mode == 'rgb_array':
                return self.latest_frame
        return None
