"""
Route Planner and Frenet Frame Projection

Key design decisions:
  - theta_err uses the ACTUAL VEHICLE YAW passed in from carla_env, NOT the
    road waypoint yaw. The original bug queried map.get_waypoint() and used
    its yaw as "vehicle heading" — this is the road tangent, not the vehicle's
    orientation, so theta_err was always near zero regardless of what the
    vehicle was doing. Heading reward was therefore useless.
  - s is NOT monotonically clamped. We allow s to decrease slightly (up to
    2 m) to handle sensor noise, but backward driving is correctly reflected
    as ds < 0 so the reward function can penalise it. The old max(prev_s, s)
    clamp silently hid backward driving from the reward signal.
  - Uses CARLA GlobalRoutePlanner (A*) when available, falls back to greedy
    waypoint sampling.
"""

import numpy as np
import carla
import networkx as nx
from scipy.interpolate import splprep, splev
from typing import List, Tuple, Optional
import math
import sys
import os


carla_api_path = r"C:\CARLA_0.9.15\WindowsNoEditor\PythonAPI\carla"
if os.path.exists(carla_api_path) and carla_api_path not in sys.path:
    sys.path.insert(0, carla_api_path)

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    USE_CARLA_PLANNER = True
except ImportError as e:
    print(f"Warning: Could not import CARLA GlobalRoutePlanner: {e}")
    USE_CARLA_PLANNER = False


class RoutePlanner:

    def __init__(self, carla_map: carla.Map, sampling_resolution: float = 2.0):
        self.map                 = carla_map
        self.sampling_resolution = sampling_resolution

        if USE_CARLA_PLANNER:
            try:
                self.grp = GlobalRoutePlanner(carla_map, sampling_resolution)
                print("Using CARLA GlobalRoutePlanner (A*)")
            except Exception as e:
                print(f"Warning: GlobalRoutePlanner init failed: {e}")
                self.grp = None
        else:
            self.grp = None

        self.route_waypoints: List = []
        self.route_spline    = None
        self.route_coords    = None
        self.total_length    = 0.0
        self.cumulative_s    = np.array([0.0])

        self._build_topology_graph()

    # ------------------------------------------------------------------
    # Graph / route planning
    # ------------------------------------------------------------------

    def _build_topology_graph(self):
        self.topology = self.map.get_topology()
        self.graph    = nx.DiGraph()
        for wp_start, wp_end in self.topology:
            loc_s = wp_start.transform.location
            loc_e = wp_end.transform.location
            dist  = loc_s.distance(loc_e)
            self.graph.add_edge(
                wp_start.id, wp_end.id, weight=dist,
                waypoint_start=wp_start, waypoint_end=wp_end
            )

    def plan_route(self, start_location: carla.Location,
                   end_location: carla.Location) -> bool:
        start_wp = self.map.get_waypoint(start_location, project_to_road=True)
        end_wp   = self.map.get_waypoint(end_location,   project_to_road=True)

        if start_wp is None or end_wp is None:
            print("Could not project locations to road.")
            return False
        if start_location.distance(end_location) < 10.0:
            print("Start and end too close.")
            return False

        self.route_waypoints = self._sample_route(start_wp, end_wp)

        if len(self.route_waypoints) < 2:
            print("Route too short.")
            return False

        try:
            self._create_route_spline()
        except Exception as e:
            print(f"Spline creation failed: {e}")
            return False

        return True

    def _sample_route(self, start_wp, end_wp):
        if USE_CARLA_PLANNER and self.grp:
            try:
                route = self.grp.trace_route(
                    start_wp.transform.location,
                    end_wp.transform.location
                )
                if route and len(route) > 0:
                    return [wp for wp, _ in route]
            except Exception:
                pass
        return self._greedy_route_sample(start_wp, end_wp)

    def _greedy_route_sample(self, start_wp, end_wp):
        waypoints     = [start_wp]
        current_wp    = start_wp
        prev_distance = current_wp.transform.location.distance(end_wp.transform.location)
        stuck_count   = 0

        for _ in range(500):
            dist_to_goal = current_wp.transform.location.distance(end_wp.transform.location)
            if dist_to_goal < self.sampling_resolution:
                waypoints.append(end_wp)
                return waypoints

            next_wps = current_wp.next(self.sampling_resolution)
            if not next_wps:
                if len(waypoints) > 10:
                    waypoints.append(end_wp)
                return waypoints

            best_wp      = min(next_wps, key=lambda wp:
                               wp.transform.location.distance(end_wp.transform.location))
            new_distance = best_wp.transform.location.distance(end_wp.transform.location)

            if new_distance >= prev_distance - 0.1:
                stuck_count += 1
                if stuck_count > 20:
                    if len(waypoints) > 10:
                        waypoints.append(end_wp)
                    return waypoints
            else:
                stuck_count = 0

            waypoints.append(best_wp)
            current_wp    = best_wp
            prev_distance = new_distance

        if len(waypoints) > 10:
            waypoints.append(end_wp)
        return waypoints

    def _create_route_spline(self):
        if len(self.route_waypoints) < 2:
            self.route_spline = None
            self.total_length = 0.0
            self.cumulative_s = np.array([0.0])
            return

        coords = np.array([
            [wp.transform.location.x,
             wp.transform.location.y,
             wp.transform.location.z]
            for wp in self.route_waypoints
        ])
        self.route_coords = coords

        distances         = np.sqrt(np.sum(np.diff(coords, axis=0) ** 2, axis=1))
        self.total_length = float(np.sum(distances))
        self.cumulative_s = np.concatenate([[0.0], np.cumsum(distances)])

        if len(self.route_waypoints) < 4:
            self.route_spline = None
            return

        _, unique_indices = np.unique(coords, axis=0, return_index=True)
        unique_indices.sort()
        unique_coords = coords[unique_indices]

        if len(unique_coords) < 4:
            self.route_spline = None
            return

        try:
            self.route_spline, _ = splprep(
                [unique_coords[:, 0], unique_coords[:, 1], unique_coords[:, 2]],
                s=1.0, k=3
            )
        except Exception:
            self.route_spline = None

    # ------------------------------------------------------------------
    # Frenet projection
    # ------------------------------------------------------------------

    def project_to_frenet(self,
                          location: carla.Location,
                          velocity: carla.Vector3D,
                          prev_s: float = 0.0,
                          vehicle_yaw_rad: Optional[float] = None
                          ) -> Tuple[float, float, float, float]:
        """
        Project vehicle state into the Frenet frame of the planned route.

        Args:
            location:        CARLA Location of the vehicle.
            velocity:        CARLA Vector3D velocity.
            prev_s:          Previous s value (used to limit backward jumps).
            vehicle_yaw_rad: Actual vehicle heading in radians from
                             vehicle.get_transform().rotation.yaw.
                             MUST be supplied by the caller. If None we fall
                             back to road waypoint yaw (less accurate).

        Returns:
            s, d, vs, theta_err
              s:         Arc-length progress along route (metres).
              d:         Lateral deviation (metres, +left).
              vs:        Longitudinal speed component (m/s).
              theta_err: Heading error vs route tangent (radians, in [-π, π]).
        """
        if not self.route_waypoints:
            return 0.0, 0.0, 0.0, 0.0

        px = location.x
        py = location.y

        best_s         = None
        best_d         = None
        best_theta_err = None
        min_dist       = float('inf')

        for i in range(len(self.route_waypoints) - 1):
            wp_a = self.route_waypoints[i].transform.location
            wp_b = self.route_waypoints[i + 1].transform.location
            ax, ay = wp_a.x, wp_a.y
            bx, by = wp_b.x, wp_b.y

            ABx = bx - ax
            ABy = by - ay
            seg_len2 = ABx * ABx + ABy * ABy
            if seg_len2 <= 1e-6:
                continue

            t = (((px - ax) * ABx + (py - ay) * ABy) / seg_len2)
            t = max(0.0, min(1.0, t))

            proj_x = ax + t * ABx
            proj_y = ay + t * ABy
            dist   = math.hypot(px - proj_x, py - proj_y)

            if dist < min_dist:
                min_dist = dist

                seg_len = math.hypot(ABx, ABy)
                s_proj  = float(self.cumulative_s[i]) + t * seg_len

                # Route tangent at this segment
                wp_yaw = math.atan2(ABy, ABx)

                # Lateral deviation (signed: positive = left of route)
                tangent = np.array([math.cos(wp_yaw), math.sin(wp_yaw)])
                lateral = np.array([-tangent[1], tangent[0]])
                d_val   = float((px - proj_x) * lateral[0] + (py - proj_y) * lateral[1])

                # --- CRITICAL FIX ---
                # Use the actual vehicle heading, not the road waypoint yaw.
                # The old code queried map.get_waypoint() here and used its
                # .rotation.yaw — that is the road tangent, NOT the vehicle's
                # heading. theta_err was always ~0, so heading reward/penalty
                # had no effect on learning.
                if vehicle_yaw_rad is not None:
                    v_yaw = vehicle_yaw_rad
                else:
                    # Fallback (less accurate but better than nothing)
                    road_wp  = self.map.get_waypoint(location, project_to_road=True)
                    v_yaw    = math.radians(road_wp.transform.rotation.yaw)

                theta_err = self._normalize_angle(v_yaw - wp_yaw)

                best_s         = s_proj
                best_d         = d_val
                best_theta_err = theta_err

        if best_s is None:
            return float(prev_s), 0.0, 0.0, 0.0

        # Allow small backward movement (noise), but prevent large teleports.
        # We do NOT hard-clamp to prev_s because that hides backward driving
        # from the reward function — ds would be 0 instead of negative.
        s = float(max(prev_s - 2.0, best_s))

        d         = float(best_d)
        theta_err = float(best_theta_err)
        speed     = math.hypot(velocity.x, velocity.y)
        vs        = speed * math.cos(theta_err)

        return s, d, vs, theta_err

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_upcoming_curvature(self, s: float, lookahead: float = 10.0) -> float:
        """Curvature at s + lookahead metres ahead. Uses binary search."""
        if not self.route_waypoints or len(self.cumulative_s) < 2:
            return 0.0

        lookahead_s   = s + lookahead
        lookahead_idx = int(np.searchsorted(self.cumulative_s, lookahead_s, side='left'))
        lookahead_idx = min(lookahead_idx, len(self.route_waypoints) - 1)

        if lookahead_idx < 2 or lookahead_idx >= len(self.route_waypoints) - 1:
            return 0.0

        wp_prev = self.route_waypoints[lookahead_idx - 1]
        wp_curr = self.route_waypoints[lookahead_idx]
        wp_next = self.route_waypoints[min(lookahead_idx + 1, len(self.route_waypoints) - 1)]

        yaw_prev = math.radians(wp_prev.transform.rotation.yaw)
        yaw_curr = math.radians(wp_curr.transform.rotation.yaw)
        yaw_next = math.radians(wp_next.transform.rotation.yaw)

        dyaw1 = self._normalize_angle(yaw_curr - yaw_prev)
        dyaw2 = self._normalize_angle(yaw_next - yaw_curr)

        ds1 = float(self.cumulative_s[lookahead_idx]     - self.cumulative_s[lookahead_idx - 1])
        ds2 = float(self.cumulative_s[min(lookahead_idx + 1, len(self.cumulative_s) - 1)]
                    - self.cumulative_s[lookahead_idx])
        ds  = (ds1 + ds2) / 2.0 if (ds1 + ds2) > 0 else self.sampling_resolution

        kappa = (dyaw2 - dyaw1) / (2.0 * ds)
        return float(np.clip(kappa, -1.0, 1.0))

    def get_distance_to_goal(self, s: float) -> float:
        return max(0.0, self.total_length - s)

    def get_road_gradient(self, location: carla.Location) -> float:
        waypoint  = self.map.get_waypoint(location, project_to_road=True)
        pitch_deg = waypoint.transform.rotation.pitch
        return math.radians(pitch_deg)

    def is_route_complete(self, s: float, threshold: float = 5.0) -> bool:
        return self.get_distance_to_goal(s) < threshold

    def visualize_route(self, world: carla.World, lifetime: float = 60.0):
        debug = world.debug
        for wp in self.route_waypoints:
            loc = wp.transform.location + carla.Location(z=0.5)
            debug.draw_point(loc, size=0.1, color=carla.Color(0, 255, 0),
                             life_time=lifetime)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle