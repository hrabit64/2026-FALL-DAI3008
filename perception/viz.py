"""Helpers for the example notebook: read a frame folder, draw perception results on the camera image."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def load_frames(folder: Path):
    """[(file, t, speed_kmh, steering_deg)]. Without frames.csv: 10 Hz, speed 0 (lane memory then assumes no motion)."""
    meta = folder / 'frames.csv'
    if meta.exists():
        with open(meta, newline='') as f:
            return [(folder / r['file'], float(r['t']), float(r['speed_kmh']), float(r['steering_deg'])) for r in csv.DictReader(f)]
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    return [(p, i * 0.1, 0.0, 0.0) for i, p in enumerate(files)]


def overlay(rgb, out, camera):
    """Returns a BGR image (cv2 order)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr[out['mask'] > 0] = (0.4 * bgr[out['mask'] > 0] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)   # lane pixels
    for b in out['boxes']:
        x1, y1, x2, y2 = map(int, b['xyxy'])
        col = (0, 0, 255) if b['name'] == 'traffic_light_red' else (0, 200, 0) if b['name'] == 'traffic_light_green' else (255, 160, 0)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 1)
        cv2.putText(bgr, f"{b['name'].split('_')[-1]} {b['confidence']:.2f}", (x1, max(8, y1 - 2)), cv2.FONT_HERSHEY_PLAIN, 0.7, col, 1)
    for line, col in zip(out['road']['lines'], ((0, 255, 255), (255, 255, 255), (0, 255, 255))):  # left edge, centre, right edge
        pts = line[line[:, 1] > 2.0]                                   # only in front of the camera
        uv, ok = camera.ground_to_pixel(pts)
        uv = uv[ok]
        if len(uv) > 1:
            cv2.polylines(bgr, [np.round(uv).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    r = out['road']
    cv2.putText(bgr, f"d0 {r['d0']:+.2f}m  head {np.degrees(r['theta0']):+.1f}deg  hw {r['hw']:.2f}m", (4, 172),
                cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)
    return bgr
