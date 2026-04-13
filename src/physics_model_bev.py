"""
physics_model.py
----------------
Longitudinal energy model based on Newton's second law.

  (mass + payload) × a = F_engine - F_drag - F_friction - (m+pl) × g × sin(θ)

Rearranged to compute engine force and instantaneous energy:

  F_inertia  = mass × accel
  F_drag     = 0.5 × ρ × Cd × A × v²
  F_friction = Cr × mass × g × cos(θ)
  F_gravity  = mass × g × sin(θ)
  F_engine   = F_inertia + F_drag + F_friction + F_gravity
  P_engine   = F_engine × v
  E_engine   = max(0, P_engine × dt)

Vehicle defaults match a Tesla Model 3:
  mass   = 1800 kg
  Cd     = 0.23
  A      = 2.22 m²

Note: wheel rotational inertia is omitted (~2.7 % correction, within CARLA
physics noise).
"""

from __future__ import annotations

import math


class PhysicsModel:
    """Longitudinal Newton physics and instantaneous energy calculator."""

    def __init__(
        self,
        mass: float = 1800.0,      # kg
        payload: float = 0.0,      # kg
        Cd: float = 0.23,          # aerodynamic drag coefficient
        A: float = 2.22,           # frontal area, m²
        rho: float = 1.225,        # air density, kg/m³
        Cr: float = 0.01,          # rolling resistance coefficient
        g: float = 9.81,           # gravitational acceleration, m/s²
        dt: float = 0.04,          # simulation timestep, s  (25 FPS)
    ) -> None:
        self.total_mass = mass + payload
        self.mass = mass
        self.Cd = Cd
        self.A = A
        self.rho = rho
        self.Cr = Cr
        self.g = g
        self.dt = dt

    # ------------------------------------------------------------------
    def compute_forces(
        self,
        v: float,
        accel: float,
        theta_road: float = 0.0,
    ) -> dict[str, float]:
        """Decompose all longitudinal forces acting on the vehicle.

        Args:
            v:          Current longitudinal speed  (m/s, ≥ 0).
            accel:      Longitudinal acceleration   (m/s²).
            theta_road: Road pitch angle (rad), positive = uphill.

        Returns:
            Dict with keys: F_inertia, F_drag, F_friction, F_gravity, F_engine.
        """
        F_inertia  = self.total_mass * accel
        F_drag     = 0.5 * self.rho * self.Cd * self.A * v * v
        F_friction = self.Cr * self.total_mass * self.g * math.cos(theta_road)
        F_gravity  = self.total_mass * self.g * math.sin(theta_road)
        F_engine   = F_inertia + F_drag + F_friction + F_gravity
        return {
            "F_inertia":  F_inertia,
            "F_drag":     F_drag,
            "F_friction": F_friction,
            "F_gravity":  F_gravity,
            "F_engine":   F_engine,
        }

    # ------------------------------------------------------------------
    def compute_energy(
        self,
        v: float,
        accel: float,
        theta_road: float = 0.0,
    ) -> float:
        """Compute energy consumed during one simulation timestep (Joules).

        E = max(0, F_engine × v × dt)
        Negative power (regenerative braking) is clipped to zero because we
        only penalise energy drawn from the battery.

        Args:
            v:          Current speed  (m/s).
            accel:      Acceleration   (m/s²).
            theta_road: Road gradient  (rad).

        Returns:
            Energy in Joules (≥ 0).
        """
        forces = self.compute_forces(v, accel, theta_road)
        P_engine = forces["F_engine"] * v
        E = max(0.0, P_engine * self.dt)
        return E

    # ------------------------------------------------------------------
    def compute_power(
        self,
        v: float,
        accel: float,
        theta_road: float = 0.0,
    ) -> float:
        """Instantaneous engine power (Watts).  May be negative.

        Args:
            v:          Speed        (m/s).
            accel:      Acceleration (m/s²).
            theta_road: Road pitch   (rad).

        Returns:
            Power in Watts.
        """
        forces = self.compute_forces(v, accel, theta_road)
        return forces["F_engine"] * v
