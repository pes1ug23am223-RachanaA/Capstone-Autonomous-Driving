"""
stereo_depth.py
---------------
Stereo depth estimator using OpenCV StereoSGBM.

Stereo pair: front-left and front-right cameras
  focal_length_px = 1000.0
  baseline_m      = 0.50 m

Depth formula: Z = (f × B) / d_px
"""

import cv2
import numpy as np


class StereoDepthEstimator:
    """Estimate per-pixel depth from a rectified stereo image pair."""

    def __init__(
        self,
        focal_length_px: float = 1000.0,
        baseline_m: float = 0.5,
        max_depth_m: float = 30.0,
        min_depth_m: float = 1.0,
    ) -> None:
        self.focal_length_px = focal_length_px
        self.baseline_m = baseline_m
        self.max_depth_m = max_depth_m
        self.min_depth_m = min_depth_m

        # numDisparities must be divisible by 16; 192 covers ~3 m – 30 m range.
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=192,
            blockSize=5,
            P1=8 * 1 * 5 ** 2,   # smoothness parameter 1
            P2=32 * 1 * 5 ** 2,  # smoothness parameter 2
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    # ------------------------------------------------------------------
    def compute_disparity(
        self,
        img_left: np.ndarray,
        img_right: np.ndarray,
    ) -> np.ndarray:
        """Compute a sub-pixel disparity map from two RGB images.

        Args:
            img_left:  (H, W, 3) uint8 RGB image from the left camera.
            img_right: (H, W, 3) uint8 RGB image from the right camera.

        Returns:
            disparity: (H, W) float32 disparity in pixels.
                       Zero values indicate invalid / occluded pixels.
        """
        gray_l = cv2.cvtColor(img_left,  cv2.COLOR_RGB2GRAY)
        gray_r = cv2.cvtColor(img_right, cv2.COLOR_RGB2GRAY)

        # OpenCV returns fixed-point × 16
        raw = self._matcher.compute(gray_l, gray_r)
        disparity = raw.astype(np.float32) / 16.0
        disparity[disparity < 0.0] = 0.0  # invalid pixels → 0
        return disparity

    # ------------------------------------------------------------------
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """Convert a disparity map to a metric depth map.

        Formula: Z = (f × B) / d_px
        Invalid pixels (disparity == 0) are set to max_depth_m.
        Result is clamped to [min_depth_m, max_depth_m].

        Args:
            disparity: (H, W) float32 disparity in pixels.

        Returns:
            depth: (H, W) float32 depth in metres.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(
                disparity > 0.0,
                (self.focal_length_px * self.baseline_m) / disparity,
                self.max_depth_m,
            ).astype(np.float32)

        depth = np.clip(depth, self.min_depth_m, self.max_depth_m)
        return depth

    # ------------------------------------------------------------------
    def compute_depth(
        self,
        img_left: np.ndarray,
        img_right: np.ndarray,
    ) -> np.ndarray:
        """Convenience wrapper: disparity → depth in one call.

        Args:
            img_left:  (H, W, 3) uint8 RGB.
            img_right: (H, W, 3) uint8 RGB.

        Returns:
            depth: (H, W) float32 depth in metres.
        """
        disparity = self.compute_disparity(img_left, img_right)
        return self.disparity_to_depth(disparity)
