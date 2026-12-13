"""Geometric camera-LiDAR late fusion: lift 2D detections to 3D using projected LiDAR points.

This is not a learned 3D detector. For each 2D box we gather LiDAR points that project into
it, pick the foreground depth cluster, reject outliers and report a 3D position with an
uncertainty and support count. Ground-truth boxes never participate.
"""

from __future__ import annotations

import numpy as np

from .geometry import invert_transform, project_points, transform_points
from .types import Detection2D, Frame, FusedMeasurement


def depth_clusters(depths: np.ndarray, gap_m: float, gap_rel: float) -> list[np.ndarray]:
    """Split 1D depths into clusters at gaps larger than max(gap_m, gap_rel * depth).
    Returns index arrays (into ``depths``) ordered from near to far."""
    if len(depths) == 0:
        return []
    order = np.argsort(depths, kind="stable")
    d = depths[order]
    gaps = np.diff(d) > np.maximum(gap_m, gap_rel * d[:-1])
    splits = np.flatnonzero(gaps) + 1
    return [order[s] for s in np.split(np.arange(len(d)), splits)]


def select_foreground(depths: np.ndarray, gap_m: float, gap_rel: float, min_points: int) -> np.ndarray | None:
    """Nearest depth cluster that is 'substantial' (>= min_points and >= 30% of the largest cluster).

    Taking the nearest substantial cluster prefers the object over background seen around its
    silhouette, while ignoring a handful of stray points (e.g. a thin pole) in front of it.
    """
    clusters = depth_clusters(depths, gap_m, gap_rel)
    if not clusters:
        return None
    largest = max(len(c) for c in clusters)
    for c in clusters:
        if len(c) >= max(min_points, 0.3 * largest):
            return c
    return None


def mad_inliers(values: np.ndarray, k: float, floor: float = 0.2) -> np.ndarray:
    """Boolean inlier mask: |v - median| <= k * 1.4826 * MAD (MAD-scaled sigma, at least ``floor``)."""
    med = np.median(values)
    sigma = max(1.4826 * np.median(np.abs(values - med)), floor / k)
    return np.abs(values - med) <= k * sigma


def shrink_box(box: np.ndarray, frac: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    return np.array([x1 + dx, y1 + dy, x2 - dx, y2 - dy])


def _in_box(uv: np.ndarray, box: np.ndarray) -> np.ndarray:
    return (uv[:, 0] >= box[0]) & (uv[:, 0] <= box[2]) & (uv[:, 1] >= box[1]) & (uv[:, 1] <= box[3])


class Fuser:
    def __init__(self, fusion_cfg: dict) -> None:
        self.cfg = fusion_cfg

    def fuse(self, frame: Frame, detections: list[Detection2D], points_ego: np.ndarray | None,
             method: str | None = None) -> list[FusedMeasurement]:
        method = method or self.cfg["method"]
        dets = [d for d in detections if d.score >= self.cfg["min_score"]]
        if points_ego is None:
            return [FusedMeasurement(d, "no_lidar", 0) for d in dets]
        uv, depth, valid = project_points(frame.K, frame.T_cam_from_ego, points_ego, frame.image_size)
        idx_valid = np.flatnonzero(valid)
        uv_v, depth_v = uv[idx_valid], depth[idx_valid]
        cand = [idx_valid[_in_box(uv_v, shrink_box(d.box, self.cfg["box_shrink"]))] for d in dets]
        if method == "naive":
            return [self._naive(frame, d, points_ego, c) for d, c in zip(dets, cand)]
        return self._robust(frame, dets, points_ego, uv, depth, idx_valid, cand)

    # ------------------------------------------------------------------ baseline
    def _naive(self, frame: Frame, det: Detection2D, pts: np.ndarray, idx: np.ndarray) -> FusedMeasurement:
        """Baseline: median of every point inside the box (no clustering, overlap or outlier handling)."""
        if len(idx) < self.cfg["min_points"]:
            return FusedMeasurement(det, "too_few_points", int(len(idx)))
        p = np.median(pts[idx, :3], axis=0)
        return self._finish(frame, det, p, p, pts[idx, :3], len(idx))

    # ------------------------------------------------------------------ proposed
    def _robust(self, frame: Frame, dets: list[Detection2D], pts: np.ndarray, uv: np.ndarray, depth: np.ndarray,
                valid_idx: np.ndarray, cand: list[np.ndarray]) -> list[FusedMeasurement]:
        """Occlusion-ordered association.

        Detections are processed near-to-far, ordered by the bottom edge of their 2D box (on a
        roughly flat road a lower bottom edge means a closer object). Each detection selects its
        foreground depth cluster from points not yet claimed, then claims every point inside its
        full (unshrunk) box whose depth lies within that cluster's depth span. Points of an
        occluding object therefore cannot leak into the box of an object behind it, and two
        detections never share points.
        """
        c = self.cfg
        claimed = np.zeros(len(depth), bool)
        out: list[FusedMeasurement | None] = [None] * len(dets)
        for i in sorted(range(len(dets)), key=lambda k: -dets[k].box[3]):
            det = dets[i]
            mine = cand[i][~claimed[cand[i]]]
            if len(mine) < c["min_points"]:
                out[i] = FusedMeasurement(det, "too_few_points", int(len(mine)))
                continue
            sel = select_foreground(depth[mine], c["depth_gap_m"], c["depth_gap_rel"], c["min_points"])
            if sel is None:
                out[i] = FusedMeasurement(det, "ambiguous_depth", int(len(mine)))
                continue
            fg = mine[sel]
            fg = fg[mad_inliers(depth[fg], c["mad_k"])]
            if len(fg) < c["min_points"]:
                out[i] = FusedMeasurement(det, "too_few_points", int(len(fg)))
                continue
            lo, hi = depth[fg].min() - 0.5, depth[fg].max() + 0.5
            in_full = valid_idx[_in_box(uv[valid_idx], det.box)]
            claimed[in_full[(depth[in_full] >= lo) & (depth[in_full] <= hi)]] = True
            claimed[fg] = True
            surface = np.median(pts[fg, :3], axis=0)
            center = self._push_along_ray(frame, surface, c["center_offset_m"].get(det.label, 0.0))
            out[i] = self._finish(frame, det, center, surface, pts[fg, :3], len(fg))
        return out  # type: ignore[return-value]

    @staticmethod
    def _push_along_ray(frame: Frame, surface: np.ndarray, offset: float) -> np.ndarray:
        """LiDAR sees the near surface; move the estimate ``offset`` meters further along the
        horizontal camera->surface ray as a crude class-size prior for the object center."""
        cam_pos = invert_transform(frame.T_cam_from_ego)[:3, 3]
        ray = surface[:2] - cam_pos[:2]
        n = np.linalg.norm(ray)
        if n < 1e-6 or offset == 0:
            return surface.copy()
        out = surface.copy()
        out[:2] += ray / n * offset
        return out

    def _finish(self, frame: Frame, det: Detection2D, center: np.ndarray, surface: np.ndarray,
                support: np.ndarray, n: int) -> FusedMeasurement:
        floor = self.cfg["sigma_floor_m"]
        rng = float(np.linalg.norm(center[:2]))
        spread = 1.4826 * np.median(np.abs(support - np.median(support, axis=0)), axis=0)
        sigma2 = spread**2 + floor**2 + (0.02 * rng) ** 2
        cov_ego = np.diag(sigma2)
        R = frame.T_world_from_ego[:3, :3]
        pos_world = transform_points(frame.T_world_from_ego, center[None])[0]
        depth = float(transform_points(frame.T_cam_from_ego, center[None])[0, 2])
        return FusedMeasurement(det, "ok", int(n), position_ego=center, surface_ego=surface, position_world=pos_world,
                                covariance=R @ cov_ego @ R.T, depth=depth)
