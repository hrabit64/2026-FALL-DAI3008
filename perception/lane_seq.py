"""UFLD lane points + temporal lane model D -> road model (same output as LaneMemory).

  UfldLanes   (180,320,3) RGB -> (3,104,2) ground points (m, ego frame) of the 3 lines [left edge, centre, right edge]
              models/ufld.onnx: UFLDv2-style row/column anchor classifier (ResNet18), 64 row anchors at 3.4..45 m ahead
              + 40 column anchors (far part of tight curves); NaN = line not found at that anchor.
  LaneSeq     step(rgb, speed_kmh, steering_deg, t) -> {'d0','theta0','hw','kappa','lines','points'}
              keeps the UFLD points of the last 3.3 s, moves them into the current car frame with the ego motion from
              speed / steering (same kinematic model as LaneMemory), and models/lane_seq_D.onnx (transformer encoder 2
              + lane-query decoder 2, 0.69 M) turns the point cloud into the road model, also outside the camera view.

ufld.onnx (238 MB) is not in the repository (GitHub file limit): it is downloaded once from the team MLflow model
registry (model lane-ufld, version 1) and checked by sha256. Credentials from the environment:
  MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD   (the shared guest account)
or run `python download_models.py`.
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

from .camera import Camera
from .models import MODELS, make_session, relative_motion, road_lines

REGISTRY = os.environ.get('MLFLOW_TRACKING_URI', 'https://mlflow.hrabit64.cloud')
REG_MODEL, REG_VERSION, REG_FILE = 'lane-ufld', 1, 'ufld.onnx'
UFLD_SHA256 = 'bc049b56cd79e0541cde32aba447fbc81ca7637d10b67362ef33942df644c91e'

# UFLD anchor layout
CROP_V0, CROP_V1 = 56, 184                     # image rows 56..179 (+4 zero rows) -> 128 x 320 input
ROW_DIST = np.geomspace(3.4, 45.0, 64)         # row anchors: image rows of these ground distances
COL_U = np.arange(4.0, 320.0, 8.0)             # 40 column anchors
EXIST_THR = 0.5
MAX_Y_M = 60.0
# temporal model inputs
OFFS = np.array([0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33])   # history frames used (10 Hz): up to 3.3 s back
ROW_KEEP = np.r_[np.arange(0, 64, 4), np.arange(64, 104, 4)]  # 16 row + 10 column anchors per line as tokens
N_FOURIER = 6


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def download_ufld(models: Path = MODELS, user: str | None = None, password: str | None = None, quiet=False) -> Path:
    """models/ufld.onnx, downloaded from the MLflow registry if missing or corrupt."""
    f = Path(models) / REG_FILE
    if f.is_file() and _sha256(f) == UFLD_SHA256:
        return f
    user = user or os.environ.get('MLFLOW_TRACKING_USERNAME')
    password = password or os.environ.get('MLFLOW_TRACKING_PASSWORD')
    if not user or not password:
        raise RuntimeError(f'{f} missing: set MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (guest account) '
                           'or run `python download_models.py`')
    auth = {'Authorization': 'Basic ' + base64.b64encode(f'{user}:{password}'.encode()).decode()}
    url = f'{REGISTRY}/model-versions/get-artifact?name={REG_MODEL}&version={REG_VERSION}&path={REG_FILE}'
    tmp = f.with_suffix('.part'); t0 = time.time(); h = hashlib.sha256(); n = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=auth), timeout=60) as r, open(tmp, 'wb') as out:
        total = int(r.headers.get('Content-Length') or 0)
        for b in iter(lambda: r.read(1 << 22), b''):
            out.write(b); h.update(b); n += len(b)
            if not quiet and total:
                print(f'\r{REG_FILE}: {n / 2**20:6.1f} / {total / 2**20:.1f} MiB', end='', file=sys.stderr, flush=True)
    if not quiet:
        print(file=sys.stderr)
    if h.hexdigest() != UFLD_SHA256:
        tmp.unlink(missing_ok=True)
        raise IOError(f'{REG_FILE}: sha256 mismatch (download corrupt)')
    tmp.replace(f)
    if not quiet:
        print(f'{REG_FILE} downloaded in {time.time() - t0:.1f}s -> {f}', file=sys.stderr)
    return f


class UfldLanes:
    """(180,320,3) RGB uint8 -> (3,104,2) float32 ground points (x right, y forward, m); rows 0..63 = row anchors,
    64..103 = column anchors; NaN where the line is absent."""

    def __init__(self, models: Path = MODELS, camera: Camera = Camera()):
        self.sess = make_session(download_ufld(models))
        self.camera = camera
        self.row_v = camera.ground_to_pixel(np.stack((np.zeros_like(ROW_DIST), ROW_DIST), 1))[0][:, 1]
        self.crop = np.zeros((1, CROP_V1 - CROP_V0, 320, 3), np.uint8)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        self.crop[0, : 180 - CROP_V0] = rgb[CROP_V0:180]
        ur, er, vc, ec = (a[0] for a in self.sess.run(None, {'image': self.crop}))      # (64,3) (64,3) (40,3) (40,3)
        R = len(self.row_v)
        uv = np.empty((3, R + len(COL_U), 2))
        uv[:, :R, 0] = ur.T; uv[:, :R, 1] = self.row_v[None]
        uv[:, R:, 0] = COL_U[None]; uv[:, R:, 1] = vc.T
        ok = np.concatenate((er.T, ec.T), 1) > EXIST_THR
        xy, okg = self.camera.pixel_to_ground(uv.reshape(-1, 2))
        xy = xy.reshape(uv.shape); okg = okg.reshape(ok.shape)
        xy[~(ok & okg & (xy[..., 1] < MAX_Y_M))] = np.nan
        return xy.astype(np.float32)


def _compose(pose, motion):
    X, Y, H = pose; cx, cy, th = motion
    c, s = math.cos(H), math.sin(H)
    return X + cx * c + cy * s, Y - cx * s + cy * c, H + th


def _to_world(pose, p):
    X, Y, H = pose; c, s = math.cos(H), math.sin(H)
    return np.stack((X + p[..., 0] * c + p[..., 1] * s, Y - p[..., 0] * s + p[..., 1] * c), -1)


def _to_local(pose, w):
    X, Y, H = pose; c, s = math.cos(H), math.sin(H)
    dx, dy = w[..., 0] - X, w[..., 1] - Y
    return np.stack((dx * c - dy * s, dx * s + dy * c), -1)


def _token_feats(loc, role, age, is_col):
    x, y = loc[..., :1] / 10.0, loc[..., 1:] / 20.0
    f = [x, y, role, age, is_col]
    for k in range(N_FOURIER):
        w = (2.0 ** k) * math.pi / 4
        f += [np.sin(w * x), np.cos(w * x), np.sin(w * y), np.cos(w * y)]
    return np.concatenate(f, -1).astype(np.float32)


class LaneSeq:
    """Temporal lane model. step(rgb, speed_kmh, steering_deg, t) -> road dict (as LaneMemory) + 'points' (UFLD of
    this frame). Feed frames in time order at ~10 Hz (as trained); reset() at a new run; a gap > max_gap_s resets."""

    def __init__(self, models: Path = MODELS, max_gap_s: float = 0.5, camera: Camera = Camera()):
        self.ufld = UfldLanes(models, camera)
        self.sess = make_session(Path(models) / 'lane_seq_D.onnx')
        self.max_gap = max_gap_s
        K, L, A = len(OFFS), 3, len(ROW_KEEP)
        self.role = np.broadcast_to(np.eye(3, dtype=np.float32)[None, :, None], (K, L, A, 3)).reshape(-1, 3)
        self.age = np.broadcast_to((OFFS / 10.0).astype(np.float32)[:, None, None], (K, L, A)).reshape(-1, 1)
        self.is_col = np.broadcast_to((np.arange(A) >= 16).astype(np.float32)[None, None], (K, L, A)).reshape(-1, 1)
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=int(OFFS[-1]) + 1)        # (pose, points) per frame
        self.pose = (0.0, 0.0, 0.0)
        self.prev = None

    def step(self, rgb: np.ndarray, speed_kmh: float, steering_deg: float, t: float) -> dict:
        if self.prev is not None:
            dt = t - self.prev[2]
            if 0 < dt <= self.max_gap:
                self.pose = _compose(self.pose, relative_motion(self.prev[0], speed_kmh, self.prev[1], steering_deg, dt))
            else:
                self.hist.clear()                            # stale history after a time gap
        self.prev = (speed_kmh, steering_deg, t)
        pts = self.ufld(rgb)
        self.hist.append((self.pose, pts))
        n = len(self.hist)
        K, A = len(OFFS), len(ROW_KEEP)
        loc = np.zeros((K, 3, A, 2), np.float32); valid = np.zeros((K, 3, A), bool)
        for j, off in enumerate(OFFS):
            if off >= n:
                continue
            ps, P = self.hist[n - 1 - off]
            P = P[:, ROW_KEEP]
            ok = np.isfinite(P[..., 0])
            if ok.any():
                loc[j][ok] = _to_local(self.pose, _to_world(ps, P[ok]))
            valid[j] = ok
        feats = _token_feats(loc.reshape(-1, 2), self.role, self.age, self.is_col)[None]
        d0, th, hw, k = self.sess.run(None, {'feats': feats, 'pad': ~valid.reshape(1, -1)})
        d0, th, hw = float(d0[0]), float(th[0]), float(hw[0])
        kappa = k[0].astype(np.float64)
        return {'d0': d0, 'theta0': th, 'hw': hw, 'kappa': kappa, 'lines': road_lines(d0, th, hw, kappa), 'points': pts}

    def history_points(self):
        """UFLD points of the frames the model sees, in the current car frame: list of (age_s, (3,104,2))"""
        n = len(self.hist); out = []
        for off in OFFS:
            if off < n:
                ps, P = self.hist[n - 1 - off]
                out.append((off / 10.0, _to_local(self.pose, _to_world(ps, P))))
        return out
