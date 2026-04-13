"""
ActionSmoother — shared utility for steering smoothing.
Import this in evaluate.py and teleop_collect.py.
"""
import numpy as np


class ActionSmoother:
    """
    Low-pass filter on action output.
    Prevents instantaneous steering snaps which are physically unrealistic.

    steer_alpha   : 0.0 = no smoothing, 1.0 = no response
    throttle_alpha: gentler smoothing on throttle/brake
    """

    def __init__(self, steer_alpha: float = 0.35,
                 throttle_alpha: float = 0.20):
        self.steer_alpha    = steer_alpha
        self.throttle_alpha = throttle_alpha
        self._prev = np.zeros(3, dtype=np.float32)

    def reset(self):
        self._prev = np.zeros(3, dtype=np.float32)

    def smooth(self, action: np.ndarray) -> np.ndarray:
        """
        action: [steer, throttle, brake]
        returns smoothed action
        """
        smoothed = np.array([
            (1 - self.steer_alpha)    * action[0] + self.steer_alpha    * self._prev[0],
            (1 - self.throttle_alpha) * action[1] + self.throttle_alpha * self._prev[1],
            (1 - self.throttle_alpha) * action[2] + self.throttle_alpha * self._prev[2],
        ], dtype=np.float32)
        self._prev = smoothed
        return smoothed