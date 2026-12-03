"""Footprint-keypoint vehicle detector (YOLO-pose, ONNX) -> vehicles on the ground (position, heading).

models/kpt_pose.onnx (+ kpt_pose.json): per vehicle a class, a box and the 4 corners of its footprint (the rectangle the
vehicle covers on the road) in camera pixels, each with a visibility probability.
Corner order (vehicle frame): 0 front-right, 1 front-left, 2 rear-left, 3 rear-right.

Ground decoding: visible corners (prob >= KPT_CONF, inside the image) are back-projected onto the flat road with the
known camera, then the class footprint rectangle is fitted to them (2-D rigid / Kabsch fit) -> centre (x, y) and yaw.
With < 2 visible corners the yaw needs a road direction (optional `road_yaw` callback, e.g. from the lane model).
Post-processing = ultralytics predict (conf 0.25, class-aware greedy NMS IoU 0.5, max 300).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .camera import Camera
from .models import MODELS, make_session

KPT_CONF = 0.5
PAD_Y = 6                                    # 180 -> 192 rows (letterbox, value 114)
# footprint (width, length) m of the simulator vehicles = the rectangles the corner labels were made from
FOOTPRINT_WL = {'delivery_motorcycle': (0.75, 1.9), 'sport_motorcycle': (0.8, 2.1), 'sedan': (1.8, 4.4), 'suv': (1.95, 4.6),
                'cargo_truck': (2.35, 6.8), 'tour_bus': (2.5, 9.0), 'container_trailer': (2.5, 12.0)}


def footprint_corners(cx, cy, yaw, length, width):
    """(4,2) corners 0 front-right, 1 front-left, 2 rear-left, 3 rear-right; ego frame x right / y forward;
    yaw = heading measured from +y towards +x (0 = same direction as the ego car)."""
    f = np.array([math.sin(yaw), math.cos(yaw)]); r = np.array([math.cos(yaw), -math.sin(yaw)])
    c = np.array([cx, cy])
    return np.array([c + f * length / 2 + r * width / 2, c + f * length / 2 - r * width / 2,
                     c - f * length / 2 - r * width / 2, c - f * length / 2 + r * width / 2])


_CANON = footprint_corners(0.0, 0.0, 0.0, 1.0, 1.0)


def decode_ground(kpt, width, length, camera: Camera, box=None, road_yaw=None):
    """kpt (4,3) camera px + vis prob -> (centre xy, yaw, n_corners used) or None.
    >= 2 visible corners: rectangle fit; 1 corner: yaw from road_yaw(xy); 0 corners: box bottom centre = near end."""
    can = _CANON * np.array([width, length])
    vis = (kpt[:, 2] >= KPT_CONF) & (kpt[:, 0] > 0.5) & (kpt[:, 0] < camera.width - 0.5) & (kpt[:, 1] < camera.height - 0.5)
    g, ok = camera.pixel_to_ground(kpt[:, :2])
    idx = np.flatnonzero(vis & ok)
    if len(idx) >= 2:
        p, q = can[idx], g[idx]
        pm, qm = p.mean(0), q.mean(0); pc, qc = p - pm, q - qm
        yaw = math.atan2(float((qc[:, 0] * pc[:, 1] - qc[:, 1] * pc[:, 0]).sum()), float((qc * pc).sum()))
        R = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        return qm - R @ pm, yaw, len(idx)
    if road_yaw is None:
        return None
    if len(idx) == 1:
        q = g[idx[0]]; yaw = road_yaw(q)
        R = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        return q - R @ can[idx[0]], yaw, 1
    if box is None:
        return None
    gb, okb = camera.pixel_to_ground(np.array([[(box[0] + box[2]) / 2, box[3]]]))
    if not okb[0]:
        return None
    yaw = road_yaw(gb[0])
    return gb[0] + np.array([math.sin(yaw), math.cos(yaw)]) * length / 2, yaw, 0


def road_yaw_from_lines(lines):
    """road_yaw callback from a road dict's 'lines' (3,N,2): direction of the centre line nearest to xy"""
    c = np.asarray(lines[1], float)
    d = np.diff(c, axis=0)

    def f(xy):
        i = int(np.clip(np.argmin(np.linalg.norm(c[:-1] - np.asarray(xy)[None], axis=1)), 0, len(d) - 1))
        return math.atan2(d[i, 0], d[i, 1])
    return f


class KeypointDetector:
    """(180,320,3) RGB uint8 -> list of vehicles:
    {'name', 'confidence', 'xyxy' camera px, 'kpt' (4,3) camera px + visibility prob,
     'xy' ground centre (m, ego frame) or None, 'yaw' rad or None, 'n_corners' used for the fit, 'width', 'length'}"""

    def __init__(self, models: Path = MODELS, conf: float = 0.25, iou: float = 0.5, max_det: int = 300, camera: Camera = Camera()):
        self.sess = make_session(models / 'kpt_pose.onnx')
        meta = json.loads((models / 'kpt_pose.json').read_text())
        self.names = {int(k): v for k, v in meta['names'].items()}
        self.nc = len(self.names)
        self.conf, self.iou, self.max_det, self.camera = conf, iou, max_det, camera
        self.buf = np.full((192, 320, 3), 114, np.uint8)

    def _nms(self, pred):
        p = pred.T
        scores = p[:, 4:4 + self.nc]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(p)), cls]
        k = conf > self.conf
        p, cls, conf = p[k], cls[k], conf[k]
        xy = np.stack((p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2), 1)
        kp = p[:, 4 + self.nc:].reshape(-1, 4, 3)
        order = np.argsort(-conf, kind='stable')[:30000]
        xy, cls, conf, kp = xy[order], cls[order], conf[order], kp[order]
        b = xy + cls[:, None] * 7680.0                     # class offset -> class-aware NMS
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        suppressed = np.zeros(len(b), bool)
        keep = []
        for i in range(len(b)):
            if suppressed[i]:
                continue
            keep.append(i)
            if len(keep) >= self.max_det:
                break
            w = np.clip(np.minimum(b[i, 2], b[:, 2]) - np.maximum(b[i, 0], b[:, 0]), 0, None)
            h = np.clip(np.minimum(b[i, 3], b[:, 3]) - np.maximum(b[i, 1], b[:, 1]), 0, None)
            inter = w * h
            suppressed |= inter / (area[i] + area - inter + 1e-9) > self.iou
        return xy[keep], conf[keep], cls[keep], kp[keep]

    def __call__(self, rgb: np.ndarray, road_yaw=None) -> list[dict]:
        self.buf[PAD_Y:PAD_Y + 180] = rgb
        x = (self.buf.astype(np.float32) * (1 / 255)).transpose(2, 0, 1)[None]
        xy, conf, cls, kp = self._nms(self.sess.run(None, {'images': x})[0][0])
        out = []
        for (x1, y1, x2, y2), score, c, k in zip(xy, conf, cls, kp):
            box = [float(np.clip(x1, 0, 320)), float(np.clip(y1 - PAD_Y, 0, 180)), float(np.clip(x2, 0, 320)), float(np.clip(y2 - PAD_Y, 0, 180))]
            if not (box[2] > box[0] and box[3] > box[1]):
                continue
            k = k.astype(np.float64).copy(); k[:, 1] -= PAD_Y
            name = self.names[int(c)]
            W, L = FOOTPRINT_WL[name]
            g = decode_ground(k, W, L, self.camera, box=box, road_yaw=road_yaw)
            ok = g is not None and bool(np.isfinite(g[0]).all())
            out.append({'name': name, 'confidence': float(score), 'xyxy': box, 'kpt': k,
                        'xy': np.asarray(g[0], float) if ok else None, 'yaw': float(g[1]) if ok else None,
                        'n_corners': int(g[2]) if ok else 0, 'width': W, 'length': L})
        return out
