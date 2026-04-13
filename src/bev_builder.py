"""
bev_builder.py
--------------
Constructs a 64×64 Bird's Eye View (BEV) occupancy grid from:
  - Per-camera YOLO detections + stereo/monocular depth
  - HD-map route waypoints and road-boundary points
  - Ego vehicle footprint (always drawn at fixed grid position)

Grid conventions
----------------
  Physical extent:
    Lateral  : -10 m (left)  to +10 m (right)   → X_ego axis, right = positive
    Longitudinal: -2.5 m (rear) to +17.5 m (front) → Z_ego axis, ahead = positive

  Grid coordinates:
    col = int( (X_ego + 10.0) / 20.0 * 64 )
    row = int( (1.0 - (Z_ego + 2.5) / 20.0) * 64 )

  Ego vehicle anchor: row=56, col=32

  Pixel values:
    0.0  free / drivable space (default)
    0.5  route centreline
    0.8  road boundary
    1.0  physically occupied (ego footprint or obstacle)

Camera → ego frame rotations
-----------------------------
  Front  (yaw=  0°): X_ego =  X_cam,  Z_ego =  Z_cam
  Left   (yaw=-90°): X_ego = -Z_cam,  Z_ego =  X_cam
  Right  (yaw=+90°): X_ego =  Z_cam,  Z_ego = -X_cam
  Rear   (yaw=180°): X_ego = -X_cam,  Z_ego = -Z_cam

Depth
-----
  Front camera : stereo depth map (metres), look up at bbox centre pixel.
  Other cameras: monocular ground-plane projection using camera height (1.4 m)
                 and pitch (-5°).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Camera-frame (X, Z) → ego-frame (X_ego, Z_ego)
# X_cam = lateral right  in camera frame
# Z_cam = forward depth  in camera frame
# ---------------------------------------------------------------------------
_CAM_TO_EGO: dict[str, tuple[int, int, int, int]] = {
    # (Xe_sign_X, Xe_sign_Z, Ze_sign_X, Ze_sign_Z)
    "front": ( 1,  0,  0,  1),  # X_ego= X,  Z_ego= Z
    "left":  ( 0, -1,  1,  0),  # X_ego=-Z,  Z_ego= X
    "right": ( 0,  1, -1,  0),  # X_ego= Z,  Z_ego=-X
    "rear":  (-1,  0,  0, -1),  # X_ego=-X,  Z_ego=-Z
}


def _camera_to_ego(
    x_cam: float,
    z_cam: float,
    camera_name: str,
) -> tuple[float, float]:
    sx_x, sx_z, sz_x, sz_z = _CAM_TO_EGO[camera_name]
    return float(sx_x * x_cam + sx_z * z_cam), float(sz_x * x_cam + sz_z * z_cam)


# ---------------------------------------------------------------------------
# World (CARLA) → ego-frame
# CARLA convention: +x = forward, +y = right, +z = up (left-handed Unreal coords)
# ---------------------------------------------------------------------------
def _world_to_ego(
    wx: float,
    wy: float,
    ego_transform: Any,
) -> tuple[float, float]:
    """Transform world (x, y) CARLA coords to ego BEV frame (X_ego, Z_ego).

    Returns:
        X_ego: lateral  (right positive)
        Z_ego: forward  (ahead positive)
    """
    ex = ego_transform.location.x
    ey = ego_transform.location.y
    yaw_rad = math.radians(ego_transform.rotation.yaw)

    dx = wx - ex
    dy = wy - ey

    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)

    # Forward in vehicle frame = cos_y·dx + sin_y·dy
    z_ego = cos_y * dx + sin_y * dy
    # Right in vehicle frame   = −sin_y·dx + cos_y·dy
    x_ego = -sin_y * dx + cos_y * dy
    return x_ego, z_ego


# ---------------------------------------------------------------------------
# Ego BEV frame → grid (row, col)
# ---------------------------------------------------------------------------
def _ego_to_grid(x_ego: float, z_ego: float) -> tuple[int, int]:
    col = int((x_ego + 10.0) / 20.0 * 64)
    row = int((1.0 - (z_ego + 2.5) / 20.0) * 64)
    return row, col


# ---------------------------------------------------------------------------
# Monocular ground-plane depth for non-front cameras
# ---------------------------------------------------------------------------
_PITCH_RAD: float = math.radians(-5.0)          # camera pitch (downward)
_CAM_HEIGHT_M: float = 1.4                       # metres above ground
_FOCAL_PX: float = 1000.0
_IMG_H_HALF: float = 900.0 / 2.0                # principal-point row = 450


def _monocular_depth(cy_px: float) -> float:
    """Estimate metric depth via ground-plane projection.

    Depression angle from horizontal:
        theta = -pitch + atan2(cy - img_h/2, f)
    Ground distance: d = H / tan(theta)
    """
    # Angle from optical axis (positive = pixel is below image centre)
    angle_from_axis = math.atan2(cy_px - _IMG_H_HALF, _FOCAL_PX)
    # Depression below horizontal (pitch is negative, so -pitch is positive)
    depression = -_PITCH_RAD + angle_from_axis
    if depression <= 1e-4:
        return 30.0          # at or above horizon
    depth = _CAM_HEIGHT_M / math.tan(depression)
    return float(np.clip(depth, 1.0, 30.0))


# ===========================================================================
class BEVBuilder:
    """Builds a (64, 64) float32 BEV occupancy grid."""

    def __init__(
        self,
        grid_size: int = 64,
        lateral_range_m: float = 10.0,   # total lateral half-width
        forward_range_m: float = 17.5,
        rear_range_m: float = 2.5,
        ego_row: int = 56,
        ego_col: int = 32,
        focal_length_px: float = 1000.0,
        ego_width_m: float = 2.0,
        ego_length_m: float = 4.5,
    ) -> None:
        self.grid_size = grid_size
        self.ego_row = ego_row
        self.ego_col = ego_col
        self.focal_length_px = focal_length_px
        self.ego_width_m = ego_width_m
        self.ego_length_m = ego_length_m

        # Metres per grid pixel (both axes have same scale: 20 m / 64 px)
        total_range_m = forward_range_m + rear_range_m  # 20 m
        self._m_per_px = total_range_m / grid_size       # 0.3125 m/px

        # Image centre column for lateral offset calculation
        self._img_cx = 1200.0 / 2.0   # 600.0 px

    # ------------------------------------------------------------------
    def _m_to_px(self, metres: float) -> int:
        """Convert a physical dimension (m) to grid pixels (rounded, min 1)."""
        return max(1, int(round(metres / self._m_per_px)))

    # ------------------------------------------------------------------
    def _draw_rect(
        self,
        grid: np.ndarray,
        centre_row: int,
        centre_col: int,
        width_m: float,
        length_m: float,
        value: float,
    ) -> None:
        """Draw a filled axis-aligned rectangle on the grid (in-place)."""
        hw = self._m_to_px(width_m / 2.0)
        hl = self._m_to_px(length_m / 2.0)

        r0 = max(0, centre_row - hl)
        r1 = min(self.grid_size, centre_row + hl + 1)
        c0 = max(0, centre_col - hw)
        c1 = min(self.grid_size, centre_col + hw + 1)

        grid[r0:r1, c0:c1] = value

    # ------------------------------------------------------------------
    def build(
        self,
        detections_per_camera: dict[str, list[dict[str, Any]]],
        depth_map: np.ndarray | None,
        route_waypoints: list[tuple[float, float]],
        road_boundary_points: list[tuple[float, float]],
        ego_transform: Any,
    ) -> np.ndarray:
        """Construct the BEV grid.

        Args:
            detections_per_camera:
                Dict keyed by camera name ('front', 'left', 'right', 'rear'),
                each value is a list of YOLO detection dicts.
            depth_map:
                (H, W) float32 stereo depth in metres for the FRONT camera.
                Pass None if unavailable (falls back to monocular).
            route_waypoints:
                List of (world_x, world_y) CARLA coordinates for the route
                centreline.
            road_boundary_points:
                List of (world_x, world_y) CARLA coordinates for lane edges.
            ego_transform:
                CARLA carla.Transform of the ego vehicle.

        Returns:
            grid: (64, 64) float32 occupancy grid.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        # ── Route centreline ──────────────────────────────────────────
        for wx, wy in route_waypoints:
            x_e, z_e = _world_to_ego(wx, wy, ego_transform)
            row, col = _ego_to_grid(x_e, z_e)
            if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                grid[row, col] = 0.5

        # ── Road boundary ─────────────────────────────────────────────
        for wx, wy in road_boundary_points:
            x_e, z_e = _world_to_ego(wx, wy, ego_transform)
            row, col = _ego_to_grid(x_e, z_e)
            if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                grid[row, col] = 0.8

        # ── Obstacle detections from each camera ──────────────────────
        for cam_name, detections in detections_per_camera.items():
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                cx_px = (x1 + x2) * 0.5
                cy_px = (y1 + y2) * 0.5
                bbox_w = x2 - x1
                bbox_h = y2 - y1

                # ── Depth ──
                if cam_name == "front" and depth_map is not None:
                    h_d, w_d = depth_map.shape
                    px = int(np.clip(cx_px, 0, w_d - 1))
                    py = int(np.clip(cy_px, 0, h_d - 1))
                    z_depth = float(depth_map[py, px])
                else:
                    z_depth = _monocular_depth(cy_px)

                # ── Physical size ──
                phys_w = bbox_w * z_depth / self.focal_length_px
                phys_l = bbox_h * z_depth / self.focal_length_px

                # ── Camera-frame lateral offset ──
                x_cam = (cx_px - self._img_cx) * z_depth / self.focal_length_px

                # ── Camera → ego frame ──
                x_ego, z_ego = _camera_to_ego(x_cam, z_depth, cam_name)

                row, col = _ego_to_grid(x_ego, z_ego)
                if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                    self._draw_rect(grid, row, col, phys_w, phys_l, 1.0)

        # ── Ego vehicle footprint (drawn last to guarantee visibility) ─
        self._draw_rect(
            grid,
            self.ego_row,
            self.ego_col,
            self.ego_width_m,
            self.ego_length_m,
            1.0,
        )

        return grid
