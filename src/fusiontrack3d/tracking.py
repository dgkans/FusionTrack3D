"""Multi-object tracking.

- ``KalmanTracker3D``: constant-velocity Kalman filter per track in the world frame (ego motion
  is removed by transforming measurements with the ego pose), gated Hungarian assignment on the
  Mahalanobis distance, tentative/confirmed/lost lifecycle.
- ``IouTracker2D``: camera-only baseline; Hungarian assignment on 2D IoU with the same lifecycle.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_2d
from .types import FusedMeasurement, TrackState

CLASS_GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "pedestrian": "pedestrian"}
INVALID = 1e9


def compatible(a: str, b: str) -> bool:
    return CLASS_GROUP.get(a, a) == CLASS_GROUP.get(b, b)


class ConstantVelocityKF:
    """State x = [p (3), v (3)] in meters and m/s. White-noise-acceleration process model."""

    def __init__(self, position: np.ndarray, pos_cov: np.ndarray, init_velocity_std: float,
                 accel_std: tuple[float, float, float]) -> None:
        self.x = np.r_[position, np.zeros(3)]
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = pos_cov
        self.P[3:, 3:] = np.eye(3) * init_velocity_std**2
        self.P[5, 5] = 0.5**2  # vertical speed of road users is small
        self.accel_std = np.asarray(accel_std, float)
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        q = self.accel_std**2
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.diag(q * dt**4 / 4)
        Q[:3, 3:] = Q[3:, :3] = np.diag(q * dt**3 / 2)
        Q[3:, 3:] = np.diag(q * dt**2)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return z - self.H @ self.x, self.H @ self.P @ self.H.T + R

    def mahalanobis2(self, z: np.ndarray, R: np.ndarray) -> float:
        y, S = self.innovation(z, R)
        return float(y @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray, R: np.ndarray) -> None:
        y, S = self.innovation(z, R)
        K = np.linalg.solve(S, self.H @ self.P).T  # P H^T S^-1 (S symmetric)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form keeps P positive semi-definite
        self.P = (self.P + self.P.T) / 2


@dataclass
class _Track:
    track_id: int
    kf: ConstantVelocityKF | None
    label_votes: dict = field(default_factory=lambda: defaultdict(float))
    hits: int = 1
    status: str = "tentative"
    time_since_update: float = 0.0
    box: np.ndarray | None = None
    score: float = 0.0
    updated: bool = True

    @property
    def label(self) -> str:
        return max(self.label_votes.items(), key=lambda kv: kv[1])[0]


class _Lifecycle:
    """Shared tentative -> confirmed -> lost -> deleted bookkeeping."""

    def __init__(self, min_hits: int, max_age_s: float) -> None:
        self.min_hits, self.max_age_s = min_hits, max_age_s
        self.reset()

    def reset(self) -> None:
        self.tracks: list[_Track] = []
        self.next_id = 1
        self.last_t: float | None = None
        self.sequence_id: str | None = None

    def _dt(self, sequence_id: str, t: float) -> float:
        if sequence_id != self.sequence_id:  # never carry tracks across sequences
            self.reset()
            self.sequence_id = sequence_id
        dt = 0.0 if self.last_t is None else t - self.last_t
        if dt < 0:
            raise ValueError(f"Timestamps must be increasing within a sequence (dt={dt:.3f}s)")
        self.last_t = t
        return dt

    def _on_hit(self, tr: _Track, label: str, score: float, box: np.ndarray | None) -> None:
        tr.hits += 1
        tr.time_since_update = 0.0
        tr.updated = True
        tr.label_votes[label] += score
        tr.score, tr.box = score, box
        if tr.hits >= self.min_hits:
            tr.status = "confirmed"  # also recovers a lost track

    def _on_miss(self, tr: _Track, dt: float) -> bool:
        """Returns False if the track should be deleted."""
        tr.updated = False
        tr.time_since_update += dt
        if tr.status == "tentative":
            return False
        tr.status = "lost"
        return tr.time_since_update <= self.max_age_s

    def _new(self, kf, label: str, score: float, box) -> _Track:
        tr = _Track(self.next_id, kf, box=box, score=score)
        tr.label_votes[label] += score
        if self.min_hits <= 1:
            tr.status = "confirmed"
        self.next_id += 1
        self.tracks.append(tr)
        return tr


class KalmanTracker3D(_Lifecycle):
    def __init__(self, trk_cfg: dict) -> None:
        super().__init__(trk_cfg["min_hits"], trk_cfg["max_age_s"])
        self.cfg = trk_cfg
        a = trk_cfg["accel_std"]
        self.accel = (a["xy"], a["xy"], a["z"])

    def step(self, sequence_id: str, frame_id: str, t: float, measurements: list[FusedMeasurement],
             T_world_from_ego: np.ndarray | None = None) -> list[TrackState]:
        dt = self._dt(sequence_id, t)
        meas = [m for m in measurements if m.status == "ok"]
        for tr in self.tracks:
            tr.kf.predict(dt)
        cost = np.full((len(self.tracks), len(meas)), INVALID)
        for i, tr in enumerate(self.tracks):
            for j, m in enumerate(meas):
                if not compatible(tr.label, m.detection.label):
                    continue
                if np.linalg.norm(tr.kf.x[:2] - m.position_world[:2]) > self.cfg["max_distance_m"]:
                    continue
                d2 = tr.kf.mahalanobis2(m.position_world, m.covariance)
                if d2 <= self.cfg["gate_chi2"]:
                    cost[i, j] = d2
        matched_t, matched_m = set(), set()
        if cost.size:
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < INVALID:
                    tr, m = self.tracks[r], meas[c]
                    tr.kf.update(m.position_world, m.covariance)
                    self._on_hit(tr, m.detection.label, m.detection.score, m.detection.box)
                    matched_t.add(r)
                    matched_m.add(c)
        survivors = []
        for i, tr in enumerate(self.tracks):
            if i in matched_t or self._on_miss(tr, dt):
                survivors.append(tr)
        self.tracks = survivors
        for j, m in enumerate(meas):
            if j not in matched_m:
                kf = ConstantVelocityKF(m.position_world, m.covariance, self.cfg["init_velocity_std"], self.accel)
                self._new(kf, m.detection.label, m.detection.score, m.detection.box)
        T_ego_from_world = None if T_world_from_ego is None else np.linalg.inv(T_world_from_ego)
        out = []
        for tr in self.tracks:
            p_ego = None if T_ego_from_world is None else T_ego_from_world[:3, :3] @ tr.kf.x[:3] + T_ego_from_world[:3, 3]
            out.append(TrackState(sequence_id, frame_id, t, tr.track_id, tr.label, tr.status,
                                  "measured" if tr.updated else "predicted", tr.box if tr.updated else None,
                                  tr.score, tr.kf.x[:3].copy(), tr.kf.x[3:].copy(), p_ego, tr.hits))
        return out


class IouTracker2D(_Lifecycle):
    """Camera-only baseline: associates boxes frame-to-frame by IoU (no motion model, no LiDAR)."""

    def __init__(self, trk_cfg: dict) -> None:
        super().__init__(trk_cfg["min_hits"], trk_cfg["max_age_s"])
        self.iou_threshold = trk_cfg["iou_tracker"]["iou_threshold"]

    def step(self, sequence_id: str, frame_id: str, t: float, detections: list) -> list[TrackState]:
        dt = self._dt(sequence_id, t)
        boxes = np.array([d.box for d in detections]).reshape(-1, 4)
        last = np.array([tr.box for tr in self.tracks]).reshape(-1, 4)
        iou = iou_2d(last, boxes)
        cost = np.where(iou >= self.iou_threshold, 1 - iou, INVALID)
        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(detections):
                if not compatible(tr.label, d.label):
                    cost[i, j] = INVALID
        matched_t, matched_d = set(), set()
        if cost.size:
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < INVALID:
                    d = detections[c]
                    self._on_hit(self.tracks[r], d.label, d.score, d.box)
                    matched_t.add(r)
                    matched_d.add(c)
        self.tracks = [tr for i, tr in enumerate(self.tracks) if i in matched_t or self._on_miss(tr, dt)]
        for j, d in enumerate(detections):
            if j not in matched_d:
                self._new(None, d.label, d.score, d.box)
        return [TrackState(sequence_id, frame_id, t, tr.track_id, tr.label, tr.status,
                           "measured" if tr.updated else "predicted", tr.box if tr.updated else None, tr.score, hits=tr.hits)
                for tr in self.tracks]
