"""ONNX Runtime wrappers for the three perception models (numpy/OpenCV only, no torch).

Pre/post-processing reproduces exactly what the models saw during training (ultralytics
letterboxing of the 320x180 camera image). Parity with the PyTorch originals is stored in
models/manifest.json ("parity").

Environment variables:
  PERC_ORT_PROVIDER  force one provider, e.g. CPUExecutionProvider
  PERC_ORT_THREADS   CPU intra-op threads (default 4)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / 'models'      # share_perception/models
VEHICLE_CLASSES = ('delivery_motorcycle', 'sport_motorcycle', 'sedan', 'suv', 'cargo_truck', 'tour_bus', 'container_trailer')
LIGHT_CLASSES = ('traffic_light_red', 'traffic_light_green')

# Lane-model road representation (ego frame: x right, y forward, metres; origin = car centre on the ground).
S_MIN, S_MAX, S_STEP = -10.0, 30.0, 0.5
N_S = round((S_MAX - S_MIN) / S_STEP) + 1          # 81
KNOT_STEP = 2.5
N_KNOTS = round((S_MAX - S_MIN) / KNOT_STEP) + 1   # 17
PAINT_HALF = 0.15
ARC = np.linspace(S_MIN, S_MAX, N_S)


def make_session(path: Path, prefer_gpu: bool = True):
    import onnxruntime as ort
    available = ort.get_available_providers()
    if 'CUDAExecutionProvider' in available and hasattr(ort, 'preload_dlls'):
        ort.preload_dlls()                        # CUDA/cuDNN from pip (onnxruntime-gpu[cuda,cudnn]); no-op otherwise
    want = os.environ.get('PERC_ORT_PROVIDER')   # e.g. CPUExecutionProvider to force CPU
    if want:
        providers = [want]
    elif prefer_gpu and 'CUDAExecutionProvider' in available:
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(os.environ.get('PERC_ORT_THREADS', '4'))
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class LaneSegmenter:
    """(180,320,3) RGB uint8 -> (180,320) uint8 lane-marking mask."""

    def __init__(self, models: Path = MODELS):
        self.sess = make_session(models / 'lane_seg.onnx')
        self.buf = np.full((192, 320, 3), 114, np.uint8)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        self.buf[6:186] = rgb
        x = (self.buf.astype(np.float32) * (1 / 255)).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {'images': x})[0][0]
        return np.ascontiguousarray(out[6:186]).astype(np.uint8)


class Detector:
    """(180,320,3) RGB uint8 -> list of dict(name, xyxy (camera px), confidence).

    Runs the one-to-many head and reproduces ultralytics' default predict post-processing
    (conf 0.25, class-aware NMS IoU 0.5, max 300 boxes) -> identical boxes to the .pt model."""

    def __init__(self, models: Path = MODELS, conf: float = 0.25, iou: float = 0.5, max_det: int = 300):
        self.sess = make_session(models / 'detector.onnx')
        manifest = json.loads((models / 'manifest.json').read_text())
        self.names = {int(k): v for k, v in manifest['models']['detector']['names'].items()}
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.buf = np.full((384, 640, 3), 114, np.uint8)

    def _nms(self, pred: np.ndarray):
        p = pred.T                                   # (5040, 4+nc)
        scores = p[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(p)), cls]
        k = conf > self.conf
        p, cls, conf = p[k], cls[k], conf[k]
        xy = np.stack((p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2), 1)
        order = np.argsort(-conf, kind='stable')[:30000]
        xy, cls, conf = xy[order], cls[order], conf[order]
        b = xy + cls[:, None] * 7680.0               # class offset -> class-aware NMS (ultralytics max_wh)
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
        return xy[keep], conf[keep], cls[keep]

    def __call__(self, rgb: np.ndarray) -> list[dict]:
        self.buf[12:372] = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR)
        x = (self.buf.astype(np.float32) * (1 / 255)).transpose(2, 0, 1)[None]
        xy, conf, cls = self._nms(self.sess.run(None, {'images': x})[0][0])
        res = []
        for (x1, y1, x2, y2), score, c in zip(xy, conf, cls):
            box = [float(np.clip(x1 / 2, 0, 320)), float(np.clip((y1 - 12) / 2, 0, 180)),
                   float(np.clip(x2 / 2, 0, 320)), float(np.clip((y2 - 12) / 2, 0, 180))]
            if box[2] > box[0] and box[3] > box[1]:
                res.append({'name': self.names[int(c)], 'xyxy': box, 'confidence': float(score)})
        return res


def raster_boxes(boxes: list[dict], names=VEHICLE_CLASSES) -> np.ndarray:
    m = np.zeros((180, 320), np.float32)
    for b in boxes:
        if b['name'] not in names:
            continue
        x1, y1, x2, y2 = b['xyxy']
        c1, r1, c2, r2 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1))), min(320, int(np.ceil(x2))), min(180, int(np.ceil(y2)))
        if c2 > c1 and r2 > r1:
            m[r1:r2, c1:c2] = 1
    return m


def relative_motion(speed0, speed1, steer0, steer1, dt, wheelbase=3.24, rear_offset=1.64, substeps=4):
    """Current hull frame in the previous frame (x right, y forward): (cx, cy, theta). Rear-axle bicycle."""
    v = (speed0 + speed1) / 2 / 3.6
    w = v / wheelbase * np.tan((steer0 + steer1) / 2 * (0.4 / 30))
    x, y, th = 0.0, -rear_offset, 0.0
    h = dt / substeps
    for _ in range(substeps):
        th += w * h / 2
        x += v * h * np.sin(th)
        y += v * h * np.cos(th)
        th += w * h / 2
    return x + rear_offset * np.sin(th), y + rear_offset * np.cos(th), th


def road_lines(d0: float, theta0: float, hw: float, kappa: np.ndarray) -> np.ndarray:
    """Road model -> (3, N_S, 2) [left edge, centre, right edge] in ego frame (numpy port)."""
    knots = np.linspace(S_MIN, S_MAX, N_KNOTS)
    k = np.interp(ARC, knots, kappa)
    i0 = round(-S_MIN / S_STEP)
    dk = (k[1:] + k[:-1]) / 2 * S_STEP
    theta = theta0 + np.concatenate((-np.cumsum(dk[:i0][::-1])[::-1], [0.0], np.cumsum(dk[i0:])))
    tx, ty = np.sin(theta), np.cos(theta)
    sx, sy = (tx[1:] + tx[:-1]) / 2 * S_STEP, (ty[1:] + ty[:-1]) / 2 * S_STEP

    def integ(step, p0):
        return p0 + np.concatenate((-np.cumsum(step[:i0][::-1])[::-1], [0.0], np.cumsum(step[i0:])))

    cx, cy = integ(sx, d0 * np.cos(theta0)), integ(sy, -d0 * np.sin(theta0))
    rx, ry = np.cos(theta), -np.sin(theta)
    off = hw - PAINT_HALF
    centre = np.stack((cx, cy), -1)
    return np.stack((np.stack((cx - rx * off, cy - ry * off), -1), centre, np.stack((cx + rx * off, cy + ry * off), -1)))


class LaneMemory:
    """Recurrent lane model. step(lane_mask, vehicle_mask, speed, steer, t) -> dict(road params, lines)."""

    def __init__(self, models: Path = MODELS, max_gap_s: float = 0.5):
        self.sess = make_session(models / 'lane_memory.onnx')
        manifest = json.loads((models / 'manifest.json').read_text())
        self.shape = tuple(manifest['models']['lane_memory']['memory_shape'])
        self.max_gap = max_gap_s
        self.reset()

    def reset(self):
        self.memory = np.zeros(self.shape, np.float32)
        self.prev = None

    def step(self, lane_mask: np.ndarray, vehicle_mask: np.ndarray, speed_kmh: float, steering_deg: float, t: float) -> dict:
        motion = np.zeros((1, 3), np.float32)
        if self.prev is not None:
            dt = t - self.prev[2]
            if 0 < dt <= self.max_gap:
                motion[0] = relative_motion(self.prev[0], speed_kmh, self.prev[1], steering_deg, dt)
            else:
                self.memory[:] = 0          # stale memory after a time gap
        d0, th0, hw, kappa, self.memory = self.sess.run(None, {
            'lane_mask': lane_mask.astype(np.float32)[None, None], 'vehicle_mask': vehicle_mask.astype(np.float32)[None, None],
            'memory': self.memory, 'motion': motion})
        self.prev = (speed_kmh, steering_deg, t)
        d0, th0, hw = float(d0[0]), float(th0[0]), float(hw[0])
        kappa = kappa[0].astype(np.float64)
        return {'d0': d0, 'theta0': th0, 'hw': hw, 'kappa': kappa, 'lines': road_lines(d0, th0, hw, kappa)}


class Perception:
    """All three models for one camera frame."""

    def __init__(self, models: Path = MODELS):
        self.seg, self.det, self.lane = LaneSegmenter(models), Detector(models), LaneMemory(models)

    def reset(self):
        self.lane.reset()

    def __call__(self, rgb, speed_kmh, steering_deg, t) -> dict:
        mask = self.seg(rgb)
        boxes = self.det(rgb)
        road = self.lane.step(mask, raster_boxes(boxes), speed_kmh, steering_deg, t)
        return {'mask': mask, 'boxes': boxes, 'road': road}
