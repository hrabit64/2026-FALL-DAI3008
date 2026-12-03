"""v2 pipeline: the models the PPO driver uses since 2026-12-03 (one call per camera frame, ~10 Hz).

  road      LaneSeq: UFLD lane points + temporal lane model D (also outside the camera view)
  vehicles  KeypointDetector: footprint corners -> ground centre + heading (yaw fallback from the road direction)
  lights    Detector boxes of class traffic_light_red / traffic_light_green
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .camera import Camera
from .keypoints import KeypointDetector, road_yaw_from_lines
from .lane_seq import LaneSeq
from .models import LIGHT_CLASSES, MODELS, Detector


class PerceptionV2:
    def __init__(self, models: Path = MODELS, camera: Camera = Camera()):
        self.lane = LaneSeq(models, camera=camera)
        self.kpt = KeypointDetector(models, camera=camera)
        self.det = Detector(models)

    def reset(self):
        self.lane.reset()

    def __call__(self, rgb: np.ndarray, speed_kmh: float, steering_deg: float, t: float) -> dict:
        road = self.lane.step(rgb, speed_kmh, steering_deg, t)
        vehicles = self.kpt(rgb, road_yaw=road_yaw_from_lines(road['lines']))
        lights = [b for b in self.det(rgb) if b['name'] in LIGHT_CLASSES]
        return {'road': road, 'vehicles': vehicles, 'lights': lights}
