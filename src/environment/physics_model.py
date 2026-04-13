"""
Physics-Grounded Energy Model
Implements longitudinal dynamics with road gradient for energy estimation.
"""

import numpy as np
import math
from typing import Dict, Tuple

MAX_LONGITUDINAL_ACCEL = 8.0       # m/s²  (~0.8 g, tyre friction limit)
MAX_ROAD_GRADIENT_DEG  = 15.0      # degrees (steeper = sensor noise)
MAX_POWER_WATTS        = 300_000.0  # W (300 kW peak)


class VehiclePhysicsModel:
    """
    Computes mechanical power and energy consumption based on:
      - Aerodynamic drag
      - Rolling resistance
      - Inertial forces
      - Gravitational forces (road gradient)
    """

    def __init__(self, config: Dict):
        self.mass      = config.get('mass',              1800.0)
        self.C_d       = config.get('drag_coefficient',  0.24)
        self.A_front   = config.get('frontal_area',      2.4)
        self.C_rr      = config.get('rolling_resistance', 0.01)
        self.rho       = config.get('air_density',       1.225)
        self.g         = 9.81

        self.prev_velocity = 0.0
        self.prev_s        = 0.0
        self.dt            = None

    def set_timestep(self, dt: float):
        self.dt = dt

    def reset(self):
        self.prev_velocity = 0.0
        self.prev_s        = 0.0

    def compute_power(self,
                      velocity: float,
                      acceleration: float,
                      theta_road: float) -> Tuple[float, Dict[str, float]]:
        """
        Compute instantaneous mechanical power.

        Args:
            velocity:     Current speed (m/s). Must be pre-clamped >= 0.
            acceleration: Longitudinal acceleration (m/s²). Caller clamps to ±8 m/s².
            theta_road:   Road gradient angle (radians).

        Returns:
            power:      Watts, clamped to [0, MAX_POWER_WATTS].
            components: Dict of force/power breakdown for logging.
        """
        accel = float(np.clip(acceleration, -MAX_LONGITUDINAL_ACCEL, MAX_LONGITUDINAL_ACCEL))

        max_grad_rad = math.radians(MAX_ROAD_GRADIENT_DEG)
        theta = float(np.clip(theta_road, -max_grad_rad, max_grad_rad))

        v = max(0.0, float(velocity))

        if v < 0.1:
            components = {
                'F_drag': 0.0, 'F_roll': 0.0, 'F_inertial': 0.0,
                'F_gravity': 0.0, 'F_total': 0.0, 'power': 0.0,
                'velocity': v, 'acceleration': accel,
                'theta_road': math.degrees(theta)
            }
            return 0.0, components

        F_drag     = 0.5 * self.rho * self.C_d * self.A_front * v ** 2
        F_roll     = self.C_rr * self.mass * self.g * math.cos(theta)
        F_inertial = self.mass * accel
        F_gravity  = self.mass * self.g * math.sin(theta)
        F_total    = F_drag + F_roll + F_inertial + F_gravity

        power = float(np.clip(F_total * v, 0.0, MAX_POWER_WATTS))

        components = {
            'F_drag':       F_drag,
            'F_roll':       F_roll,
            'F_inertial':   F_inertial,
            'F_gravity':    F_gravity,
            'F_total':      F_total,
            'power':        power,
            'velocity':     v,
            'acceleration': accel,
            'theta_road':   math.degrees(theta)
        }
        return power, components

    def compute_power_from_state(self,
                                  s: float,
                                  velocity: float,
                                  theta_road: float) -> Tuple[float, Dict[str, float]]:
        """Compute power using discrete-time finite-difference acceleration."""
        if self.dt is None:
            raise ValueError("Timestep not set. Call set_timestep() first.")
        acceleration      = (velocity - self.prev_velocity) / self.dt
        power, components = self.compute_power(velocity, acceleration, theta_road)
        self.prev_velocity = velocity
        self.prev_s        = s
        return power, components

    def compute_jerk(self, acceleration: float, prev_acceleration: float) -> float:
        if self.dt is None:
            return 0.0
        return (acceleration - prev_acceleration) / self.dt

    def get_optimal_speed_flat_road(self, alpha: float, lambda_E: float) -> float:
        numerator   = alpha - lambda_E * self.C_rr * self.mass * self.g
        denominator = 1.5 * lambda_E * self.rho * self.C_d * self.A_front
        if denominator <= 0 or numerator <= 0:
            return 0.0
        return math.sqrt(numerator / denominator)