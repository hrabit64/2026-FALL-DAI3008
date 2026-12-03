"""Pinhole model of the assignment3 front camera and flat-ground (IPM) projection.

Parameters of the assignment3 simulator front camera:
  * eye = hull centre + 1.2 m forward, 1.5 m above ground
  * looks 20 m ahead at 1.5 - 20*tan(8 deg)  -> pitch exactly 8 deg down
  * horizontal FOV 80 deg, square pixels, rendered 640x360 then INTER_AREA to 320x180

Ego frame used everywhere in this package: origin at the hull centre on the ground,
x to the right, y forward (metres).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int = 320
    height: int = 180
    hfov_deg: float = 80.0
    pitch_deg: float = 8.0
    mount_height_m: float = 1.5
    mount_forward_m: float = 1.2

    @property
    def fx(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def cx(self) -> float:
        # Pixel-index coordinates: pixel i covers [i, i+1), so the optical centre is at W/2 - 0.5.
        return self.width / 2 - 0.5

    @property
    def cy(self) -> float:
        return self.height / 2 - 0.5

    @property
    def horizon_v(self) -> float:
        """Image row of the horizon (points at infinity on the ground plane)."""
        return self.cy - self.fx * math.tan(math.radians(self.pitch_deg))

    def ground_to_pixel(self, xy: np.ndarray, z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Ego-frame points (N,2) at height z -> pixel (u,v) (N,2) and a validity mask (in front of camera)."""
        p = np.asarray(xy, float).reshape(-1, 2)
        fwd = p[:, 1] - self.mount_forward_m
        up = z - self.mount_height_m
        c, s = math.cos(math.radians(self.pitch_deg)), math.sin(math.radians(self.pitch_deg))
        depth = c * fwd - s * up          # along optical axis
        down = -s * fwd - c * up          # image-down component
        ok = depth > 0.1
        uv = np.full_like(p, np.nan)
        uv[ok, 0] = self.cx + self.fx * p[ok, 0] / depth[ok]
        uv[ok, 1] = self.cy + self.fx * down[ok] / depth[ok]
        return uv, ok

    def pixel_to_ground(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N,2) -> ego-frame ground points (N,2); rows at/above the horizon are invalid."""
        q = np.asarray(uv, float).reshape(-1, 2)
        right = (q[:, 0] - self.cx) / self.fx
        down = (q[:, 1] - self.cy) / self.fx
        c, s = math.cos(math.radians(self.pitch_deg)), math.sin(math.radians(self.pitch_deg))
        # Ray direction in ego axes for camera ray (right, down, 1).
        ray_up = -down * c - s
        ray_fwd = -down * s + c
        ok = ray_up < -1e-6
        t = np.where(ok, -self.mount_height_m / np.where(ok, ray_up, -1.0), np.nan)
        xy = np.column_stack((right * t, self.mount_forward_m + ray_fwd * t))
        xy[~ok] = np.nan
        return xy, ok
