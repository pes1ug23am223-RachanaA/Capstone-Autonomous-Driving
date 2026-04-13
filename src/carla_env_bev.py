"""
carla_env.py
------------
Gymnasium environment wrapping the CARLA simulator.

Observation space (Dict):
  'bev'    : (64, 64) float32  – BEV occupancy grid from cameras + HD map
  'scalar' : (6,)     float32  – normalised ego state
             [v/30, s/1000, d/5, theta/π, kappa×10, d_goal/1000]

Action space:  Box([-0.3, 0.0, 0.0], [0.3, 1.0, 1.0])
               [steer, throttle, brake]

Synchronous mode at 25 FPS (dt = 0.04 s).

Cameras
-------
  4 perception cameras  (front, left, right, rear)   → YOLO detection
  2 forward-facing stereo cameras (front_l, front_r)  → stereo depth
    Baseline = 0.5 m, front_l at y = -0.25 m,
                       front_r at y = +0.25 m

Reward  (see config.yaml for coefficient values)
-------
  r_progress  = α  × ds
  r_speed     = β  × v × lane_ok
  r_energy    = -λe × E
  r_lateral   = -λl × d²
  r_heading   = -λh × θ²
  r_brake     = -λb × brake
  r_jerk      = -λj × (Δaccel)²
  r_still     = still_penalty   if ds < threshold
  r_speed_cap = -λs × max(0, v − v_target)²

Terminal rewards:  collision −200, lane_violation −30×|d|, goal +500
"""

from __future__ import annotations

import math
import os
import queue
import random
import sys
import time
from pathlib import Path
from typing import Any

import carla
import numpy as np
import gymnasium as gym
import yaml

# ── sibling imports (src/ is flat) ────────────────────────────────────────
_SRC = Path(__file__).parent
sys.path.insert(0, str(_SRC))

from bev_builder    import BEVBuilder
from physics_model_bev  import PhysicsModel
from stereo_depth   import StereoDepthEstimator
from yolo_detector  import YOLODetector


# ===========================================================================
# Helpers
# ===========================================================================
def _carla_img_to_rgb(image: carla.Image) -> np.ndarray:
    """Convert a CARLA Image to an (H, W, 3) uint8 RGB numpy array."""
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))  # BGRA
    return array[:, :, :3][:, :, ::-1].copy()              # RGB


def _camera_transform(x: float, y: float, z: float, yaw: float, pitch: float) -> carla.Transform:
    return carla.Transform(
        carla.Location(x=x, y=y, z=z),
        carla.Rotation(pitch=pitch, yaw=yaw, roll=0.0),
    )


# ===========================================================================
class CarlaEnv(gym.Env):
    """CARLA-based autonomous driving environment for PPO training."""

    metadata = {"render_modes": []}

    # ------------------------------------------------------------------
    def __init__(
        self,
        config_path: str | None = None,
        training_phase: int = 2,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        # ── Config ────────────────────────────────────────────────────
        if config_path is None:
            config_path = str(Path(__file__).parents[1] / "config" / "config.yaml")
        with open(config_path, "r") as fh:
            self.cfg = yaml.safe_load(fh)

        self.training_phase = training_phase

        # ── Spaces ────────────────────────────────────────────────────
        self.action_space = gym.spaces.Box(
            low=np.array([-0.3, 0.0, 0.0], dtype=np.float32),
            high=np.array([0.3, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Dict(
            {
                "bev":    gym.spaces.Box(0.0, 1.0, shape=(64, 64), dtype=np.float32),
                "scalar": gym.spaces.Box(
                    -np.inf, np.inf, shape=(6,), dtype=np.float32
                ),
            }
        )

        # ── Perception subsystems ─────────────────────────────────────
        stereo_cfg = self.cfg["stereo"]
        self.stereo_estimator = StereoDepthEstimator(
            focal_length_px=stereo_cfg["focal_length_px"],
            baseline_m=stereo_cfg["baseline_m"],
            max_depth_m=stereo_cfg["max_depth_m"],
            min_depth_m=stereo_cfg["min_depth_m"],
        )

        yolo_cfg = self.cfg["yolo"]
        perc_cfg = self.cfg["perception"]
        self.detector = YOLODetector(
            model_path=yolo_cfg["model"],
            confidence_threshold=yolo_cfg["confidence"],
            device=yolo_cfg["device"],
            imgsz=yolo_cfg["imgsz"],
            obstacle_classes=perc_cfg["obstacle_classes"],
        )

        bev_cfg   = self.cfg["bev"]
        veh_cfg   = self.cfg["vehicle"]
        cam_cfg   = self.cfg["cameras"]
        self.bev_builder = BEVBuilder(
            grid_size=bev_cfg["grid_size"],
            lateral_range_m=bev_cfg["lateral_range_m"],
            forward_range_m=bev_cfg["forward_range_m"],
            rear_range_m=bev_cfg["rear_range_m"],
            ego_row=bev_cfg["ego_row"],
            ego_col=bev_cfg["ego_col"],
            focal_length_px=cam_cfg["focal_length_px"],
            ego_width_m=veh_cfg["ego_width"],
            ego_length_m=veh_cfg["ego_length"],
        )

        self.physics = PhysicsModel(
            mass=veh_cfg["mass"],
            payload=veh_cfg["payload"],
            Cd=veh_cfg["drag_coefficient"],
            A=veh_cfg["frontal_area"],
            rho=veh_cfg["air_density"],
            Cr=veh_cfg["rolling_resistance"],
            dt=self.cfg["carla"]["delta_seconds"],
        )

        # ── CARLA connection ──────────────────────────────────────────
        carla_cfg = self.cfg["carla"]
        self._client = carla.Client(carla_cfg["host"], carla_cfg["port"])
        self._client.set_timeout(carla_cfg["timeout"])
        self._world  = self._client.load_world(carla_cfg["town"])
        self._map    = self._world.get_map()

        # Synchronous mode
        settings = self._world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = carla_cfg["delta_seconds"]
        self._world.apply_settings(settings)
        self._traffic_manager = self._client.get_trafficmanager()
        self._traffic_manager.set_synchronous_mode(True)

        # ── Episode state ─────────────────────────────────────────────
        self._vehicle:       carla.Vehicle | None = None
        self._camera_actors: list[carla.Actor]    = []
        self._npc_actors:    list[carla.Actor]     = []
        self._collision_sensor: carla.Actor | None = None

        self._img_queues:   dict[str, queue.Queue] = {}
        self._collision_flag: bool = False

        self._step:        int   = 0
        self._prev_v:      float = 0.0
        self._prev_accel:  float = 0.0
        self._route_pts:   list  = []  # list of carla.Waypoint
        self._route_progress_idx: int = 0
        self._s:           float = 0.0   # arc-length progress
        self._prev_s:      float = 0.0

        # Safety / reward params
        self._r_cfg   = self.cfg["reward"]
        self._saf_cfg = self.cfg["safety"]
        self._ep_cfg  = self.cfg["episode"]

    # ==================================================================
    # Internal helpers
    # ==================================================================
    def _tick(self) -> None:
        self._world.tick()

    # ------------------------------------------------------------------
    def _spawn_vehicle(self, spawn_tf: carla.Transform) -> carla.Vehicle:
        bp_lib = self._world.get_blueprint_library()
        bp = bp_lib.find(self.cfg["vehicle"]["blueprint"])
        bp.set_attribute("role_name", "hero")
        actor = self._world.try_spawn_actor(bp, spawn_tf)
        if actor is None:
            # Try a nearby spot
            spawns = self._map.get_spawn_points()
            for sp in spawns:
                actor = self._world.try_spawn_actor(bp, sp)
                if actor is not None:
                    break
        if actor is None:
            raise RuntimeError("Failed to spawn ego vehicle.")
        return actor

    # ------------------------------------------------------------------
    def _attach_cameras(self) -> None:
        """Attach 4 perception cameras + 2 stereo cameras to the vehicle."""
        cam_cfg = self.cfg["cameras"]
        w = cam_cfg["resolution_w"]
        h = cam_cfg["resolution_h"]
        fov = cam_cfg["fov"]
        pitch = cam_cfg["pitch"]
        bp_lib = self._world.get_blueprint_library()

        def _make_bp() -> carla.ActorBlueprint:
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(w))
            bp.set_attribute("image_size_y", str(h))
            bp.set_attribute("fov", str(fov))
            return bp

        # ── 4 perception cameras ──────────────────────────────────────
        perception_defs = {
            "front": cam_cfg["front"],
            "left":  cam_cfg["left"],
            "right": cam_cfg["right"],
            "rear":  cam_cfg["rear"],
        }
        for name, pos in perception_defs.items():
            tf = _camera_transform(
                x=pos["x"], y=0.0, z=pos["z"], yaw=pos["yaw"], pitch=pitch
            )
            bp = _make_bp()
            actor = self._world.spawn_actor(bp, tf, attach_to=self._vehicle)
            q: queue.Queue = queue.Queue(maxsize=2)
            actor.listen(lambda img, _q=q: _q.put(_carla_img_to_rgb(img)))
            self._img_queues[name] = q
            self._camera_actors.append(actor)

        # ── Stereo pair (both forward-facing, separated by 0.5 m) ─────
        baseline_half = cam_cfg["baseline_m"] / 2.0
        front_x = cam_cfg["front"]["x"]
        front_z = cam_cfg["front"]["z"]
        for name, y_off in [("stereo_l", -baseline_half), ("stereo_r", +baseline_half)]:
            tf = _camera_transform(
                x=front_x, y=y_off, z=front_z, yaw=0.0, pitch=pitch
            )
            bp = _make_bp()
            actor = self._world.spawn_actor(bp, tf, attach_to=self._vehicle)
            q = queue.Queue(maxsize=2)
            actor.listen(lambda img, _q=q: _q.put(_carla_img_to_rgb(img)))
            self._img_queues[name] = q
            self._camera_actors.append(actor)

    # ------------------------------------------------------------------
    def _attach_collision_sensor(self) -> None:
        bp = self._world.get_blueprint_library().find("sensor.other.collision")
        tf = carla.Transform()
        sensor = self._world.spawn_actor(bp, tf, attach_to=self._vehicle)
        sensor.listen(lambda _: setattr(self, "_collision_flag", True))
        self._collision_sensor = sensor

    # ------------------------------------------------------------------
    def _plan_route(self, spawn_idx: int, dest_idx: int) -> list:
        """Plan a route from spawn to destination using GlobalRoutePlanner."""
        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner
        except ImportError:
            from carla_agent_files.global_route_planner import GlobalRoutePlanner

        spawns = self._map.get_spawn_points()
        sp = spawns[spawn_idx % len(spawns)]
        dp = spawns[dest_idx % len(spawns)]

        grp = GlobalRoutePlanner(self._map, sampling_resolution=2.0)
        route = grp.trace_route(sp.location, dp.location)
        # route is list of (Waypoint, RoadOption)
        return [wp for wp, _ in route]

    # ------------------------------------------------------------------
    def _spawn_npcs(self, n_vehicles: int) -> None:
        if n_vehicles <= 0:
            return
        bp_lib = self._world.get_blueprint_library()
        vehicle_bps = bp_lib.filter("vehicle.*")
        spawns = random.sample(self._map.get_spawn_points(), min(n_vehicles, 20))
        for sp in spawns:
            bp = random.choice(vehicle_bps)
            actor = self._world.try_spawn_actor(bp, sp)
            if actor:
                actor.set_autopilot(True, self._traffic_manager.get_port())
                self._npc_actors.append(actor)

    # ------------------------------------------------------------------
    def _get_images(self) -> dict[str, np.ndarray]:
        imgs: dict[str, np.ndarray] = {}
        for name, q in self._img_queues.items():
            try:
                imgs[name] = q.get(timeout=1.0)
            except queue.Empty:
                cfg = self.cfg["cameras"]
                imgs[name] = np.zeros(
                    (cfg["resolution_h"], cfg["resolution_w"], 3), dtype=np.uint8
                )
        return imgs

    # ------------------------------------------------------------------
    def _nearest_waypoint_idx(self) -> int:
        if not self._route_pts:
            return 0
        loc = self._vehicle.get_location()
        best, best_d = 0, float("inf")
        start = max(0, self._route_progress_idx - 5)
        for i in range(start, len(self._route_pts)):
            wp_loc = self._route_pts[i].transform.location
            d = loc.distance(wp_loc)
            if d < best_d:
                best_d = d
                best = i
        return best

    # ------------------------------------------------------------------
    def _compute_ego_state(self) -> dict[str, float]:
        """Return ego state dict used for scalar obs and reward."""
        vel = self._vehicle.get_velocity()
        v  = math.sqrt(vel.x**2 + vel.y**2)

        nidx = self._nearest_waypoint_idx()
        self._route_progress_idx = nidx

        # Arc-length progress
        if nidx > 0:
            s = sum(
                self._route_pts[i].transform.location.distance(
                    self._route_pts[i - 1].transform.location
                )
                for i in range(1, nidx + 1)
            )
        else:
            s = 0.0

        ds = s - self._prev_s
        self._prev_s = s
        self._s = s

        # Lateral deviation and heading error vs nearest waypoint
        wp = self._route_pts[nidx] if self._route_pts else None
        if wp is not None:
            ego_tf  = self._vehicle.get_transform()
            ego_loc = ego_tf.location
            wp_loc  = wp.transform.location
            wp_yaw  = math.radians(wp.transform.rotation.yaw)
            ego_yaw = math.radians(ego_tf.rotation.yaw)

            dx = ego_loc.x - wp_loc.x
            dy = ego_loc.y - wp_loc.y

            # Lateral deviation: signed distance from route
            d = -dx * math.sin(wp_yaw) + dy * math.cos(wp_yaw)
            theta_err = ego_yaw - wp_yaw
            # Wrap to [-π, π]
            theta_err = (theta_err + math.pi) % (2 * math.pi) - math.pi
        else:
            d, theta_err = 0.0, 0.0

        # Curvature (look ahead a few waypoints)
        kappa = 0.0
        if wp is not None and nidx + 3 < len(self._route_pts):
            wp2 = self._route_pts[nidx + 3]
            delta_yaw = math.radians(wp2.transform.rotation.yaw - wp.transform.rotation.yaw)
            delta_yaw = (delta_yaw + math.pi) % (2 * math.pi) - math.pi
            arc = wp.transform.location.distance(wp2.transform.location)
            kappa = delta_yaw / max(arc, 1e-3)

        # Distance to goal
        if self._route_pts:
            goal_loc = self._route_pts[-1].transform.location
            d_goal = self._vehicle.get_location().distance(goal_loc)
        else:
            d_goal = 0.0

        return {
            "v":         v,
            "s":         s,
            "ds":        ds,
            "d":         d,
            "theta_err": theta_err,
            "kappa":     kappa,
            "d_goal":    d_goal,
        }

    # ------------------------------------------------------------------
    def _build_obs(self) -> dict[str, np.ndarray]:
        imgs = self._get_images()

        # Stereo depth for front camera
        depth_map = None
        if "stereo_l" in imgs and "stereo_r" in imgs:
            depth_map = self.stereo_estimator.compute_depth(
                imgs["stereo_l"], imgs["stereo_r"]
            )

        # YOLO detections on each perception camera
        detections: dict[str, list] = {}
        for cam in ["front", "left", "right", "rear"]:
            if cam in imgs:
                detections[cam] = self.detector.detect(imgs[cam])
            else:
                detections[cam] = []

        # HD map waypoints for BEV
        route_wps   = []
        boundary_pts = []
        ego_tf = self._vehicle.get_transform()

        for wp in self._route_pts:
            loc = wp.transform.location
            route_wps.append((loc.x, loc.y))
            # Left and right lane boundaries
            for sign in (-1.0, 1.0):
                width = wp.lane_width / 2.0
                yaw_r = math.radians(wp.transform.rotation.yaw)
                bx = loc.x + sign * width * (-math.sin(yaw_r))
                by = loc.y + sign * width * math.cos(yaw_r)
                boundary_pts.append((bx, by))

        bev = self.bev_builder.build(
            detections_per_camera=detections,
            depth_map=depth_map,
            route_waypoints=route_wps,
            road_boundary_points=boundary_pts,
            ego_transform=ego_tf,
        )

        # Scalar state
        state = self._compute_ego_state()
        scalar = np.array(
            [
                state["v"]         / 30.0,
                state["s"]         / 1000.0,
                state["d"]         / 5.0,
                state["theta_err"] / math.pi,
                state["kappa"]     * 10.0,
                state["d_goal"]    / 1000.0,
            ],
            dtype=np.float32,
        )

        # Cache state for reward computation
        self._last_state = state

        return {"bev": bev, "scalar": scalar}

    # ------------------------------------------------------------------
    def _compute_reward(self, action: np.ndarray) -> float:
        rc  = self._r_cfg
        sfc = self._saf_cfg
        st  = self._last_state

        steer, throttle, brake = float(action[0]), float(action[1]), float(action[2])
        v        = st["v"]
        ds       = st["ds"]
        d        = st["d"]
        theta_err = st["theta_err"]

        # Acceleration and jerk
        accel      = (v - self._prev_v) / self.physics.dt
        delta_accel = accel - self._prev_accel
        self._prev_v     = v
        self._prev_accel = accel

        # Energy
        E = self.physics.compute_energy(v, accel)

        # Lane status
        lane_ok = 1.0 if abs(d) < sfc["max_lateral_deviation"] else 0.0

        r_progress  = rc["alpha_progress"] * ds
        r_speed     = rc["beta_speed"] * v * lane_ok
        r_energy    = -rc["lambda_energy"] * E
        r_lateral   = -rc["lambda_lateral"] * d ** 2
        r_heading   = -rc["lambda_heading"] * theta_err ** 2
        r_brake     = -rc["lambda_brake"] * brake
        r_jerk      = -rc["lambda_jerk"] * delta_accel ** 2
        r_still     = rc["still_penalty"] if ds < rc["still_threshold_ds"] else 0.0
        r_speed_cap = -rc["lambda_speed_cap"] * max(0.0, v - sfc["target_speed"]) ** 2

        total = (
            r_progress + r_speed + r_energy + r_lateral
            + r_heading + r_brake + r_jerk + r_still + r_speed_cap
        )
        return float(total)

    # ------------------------------------------------------------------
    def _is_terminated(self) -> tuple[bool, float]:
        """Returns (terminated, terminal_reward)."""
        rc  = self._r_cfg
        sfc = self._saf_cfg
        st  = self._last_state

        if self._collision_flag:
            return True, rc["collision_penalty"]

        if abs(st["d"]) > sfc["max_lateral_deviation"]:
            return True, -rc["lambda_lane_violation"] * abs(st["d"])

        if st["d_goal"] < rc["goal_threshold"]:
            return True, rc["goal_reached_reward"]

        return False, 0.0

    # ==================================================================
    # Gymnasium API
    # ==================================================================
    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, np.ndarray], dict]:
        super().reset(seed=seed)

        self._cleanup()

        # ── Domain randomisation (Phase 3) ───────────────────────────
        if self.training_phase >= 3:
            self._randomise_weather()

        # ── Choose route from curriculum ──────────────────────────────
        cur = self.cfg["curriculum"]["stages"][0]
        spawn_idx = cur["spawn_idx"]
        dest_idx  = cur["dest_idx"]
        self._route_pts = self._plan_route(spawn_idx, dest_idx)

        # Spawn ego at first route waypoint
        if self._route_pts:
            spawn_tf = self._route_pts[0].transform
            spawn_tf.location.z += 0.3
        else:
            spawn_tf = self._map.get_spawn_points()[spawn_idx]

        self._vehicle = self._spawn_vehicle(spawn_tf)
        self._attach_cameras()
        self._attach_collision_sensor()

        # NPC vehicles
        n_vehicles = self.cfg["traffic"]["n_vehicles"]
        if self.training_phase >= 3 and n_vehicles > 0:
            self._spawn_npcs(n_vehicles)

        # ── Warm-up reset sequence ─────────────────────────────────────
        # 20 ticks to engage drivetrain
        for _ in range(20):
            self._vehicle.apply_control(
                carla.VehicleControl(throttle=0.5, brake=0.0, hand_brake=False)
            )
            self._tick()
        # 10 ticks to brake to standstill
        for _ in range(10):
            self._vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False)
            )
            self._tick()
        # Release and settle
        self._vehicle.apply_control(
            carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False)
        )
        for _ in range(5):
            self._tick()

        # ── Reset state ────────────────────────────────────────────────
        self._step             = 0
        self._prev_v           = 0.0
        self._prev_accel       = 0.0
        self._collision_flag   = False
        self._route_progress_idx = 0
        self._s                = 0.0
        self._prev_s           = 0.0
        self._last_state: dict = {}

        self._tick()
        obs = self._build_obs()
        return obs, {}

    # ------------------------------------------------------------------
    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        steer    = float(np.clip(action[0], -0.3, 0.3))
        throttle = float(np.clip(action[1],  0.0, 1.0))
        brake    = float(np.clip(action[2],  0.0, 1.0))

        # Mutual exclusion: throttle and brake shouldn't both be high
        if throttle > 0.1 and brake > 0.1:
            if throttle >= brake:
                brake = 0.0
            else:
                throttle = 0.0

        ctrl = carla.VehicleControl(
            throttle=throttle,
            steer=steer,
            brake=brake,
            hand_brake=False,
            manual_gear_shift=False,
        )
        self._vehicle.apply_control(ctrl)
        self._tick()

        obs = self._build_obs()
        reward = self._compute_reward(action)

        terminated, term_reward = self._is_terminated()
        reward += term_reward

        self._step += 1
        truncated = self._step >= self._ep_cfg["max_steps"]

        info: dict[str, Any] = {
            "step":     self._step,
            "v":        self._last_state.get("v", 0.0),
            "d":        self._last_state.get("d", 0.0),
            "s":        self._last_state.get("s", 0.0),
            "d_goal":   self._last_state.get("d_goal", 0.0),
            "collision":self._collision_flag,
        }

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self) -> None:
        pass  # headless; use CARLA's built-in spectator for visualisation

    # ------------------------------------------------------------------
    def close(self) -> None:
        self._cleanup()
        # Restore asynchronous mode
        try:
            settings = self._world.get_settings()
            settings.synchronous_mode    = False
            settings.fixed_delta_seconds = None
            self._world.apply_settings(settings)
        except Exception:
            pass

    # ==================================================================
    # Private helpers
    # ==================================================================
    def _cleanup(self) -> None:
        actors = (
            self._camera_actors
            + self._npc_actors
            + ([self._collision_sensor] if self._collision_sensor else [])
            + ([self._vehicle] if self._vehicle else [])
        )
        for a in actors:
            try:
                if a is not None and a.is_alive:
                    a.destroy()
            except Exception:
                pass

        self._vehicle          = None
        self._camera_actors    = []
        self._npc_actors        = []
        self._collision_sensor = None
        self._img_queues       = {}
        self._collision_flag   = False

    # ------------------------------------------------------------------
    def _randomise_weather(self) -> None:
        """Apply random weather preset for domain randomisation (Phase 3)."""
        presets = [
            carla.WeatherParameters.ClearNoon,
            carla.WeatherParameters.CloudyNoon,
            carla.WeatherParameters.WetNoon,
            carla.WeatherParameters.WetCloudyNoon,
            carla.WeatherParameters.SoftRainNoon,
            carla.WeatherParameters.MidRainSunset,
            carla.WeatherParameters.HardRainNoon,
            carla.WeatherParameters.ClearSunset,
            carla.WeatherParameters.CloudySunset,
            carla.WeatherParameters.WetSunset,
        ]
        self._world.set_weather(random.choice(presets))
