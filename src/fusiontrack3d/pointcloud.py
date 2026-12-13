"""Point-cloud preprocessing in the ego frame: ROI crop, voxel downsampling, RANSAC ground removal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FilterResult:
    points: np.ndarray  # (M, 4) non-ground points inside the ROI
    num_raw: int
    num_roi: int
    num_voxel: int
    num_ground: int
    ground_plane: np.ndarray | None  # (a, b, c, d) with a*x + b*y + c*z + d = 0, unit normal, c > 0


def crop_roi(points: np.ndarray, roi: dict) -> np.ndarray:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    m = (x >= roi["x"][0]) & (x <= roi["x"][1]) & (y >= roi["y"][0]) & (y <= roi["y"][1]) & (z >= roi["z"][0]) & (z <= roi["z"][1])
    return points[m]


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Keep the first point of each occupied voxel (deterministic; preserves original coordinates)."""
    if voxel <= 0 or len(points) == 0:
        return points
    keys = np.floor(points[:, :3] / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


def fit_ground_ransac(points: np.ndarray, distance: float, iterations: int, max_tilt_deg: float, seed: int = 0,
                      max_height: float = 1.0) -> tuple[np.ndarray | None, np.ndarray]:
    """Fit the dominant near-horizontal plane among low points with RANSAC.

    Candidates are restricted to points below ``max_height`` (ego origin is at ground level), and
    plane normals must be within ``max_tilt_deg`` of +z so a vehicle side or wall cannot win.
    Returns (plane, inlier_mask over all points).
    """
    n = len(points)
    if n < 3:
        return None, np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(points[:, 2] < max_height)
    if len(cand) < 3:
        return None, np.zeros(n, bool)
    xyz = points[:, :3]
    best, best_count = None, -1
    cos_tilt = np.cos(np.deg2rad(max_tilt_deg))
    sub = xyz[cand]
    for _ in range(iterations):
        p = sub[rng.choice(len(sub), 3, replace=False)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        if normal[2] < cos_tilt:
            continue
        d = -normal @ p[0]
        count = int((np.abs(sub @ normal + d) < distance).sum())
        if count > best_count:
            best, best_count = np.r_[normal, d], count
    if best is None:
        return None, np.zeros(n, bool)
    # Least-squares refinement on inliers (z = a x + b y + c)
    inl = np.abs(sub @ best[:3] + best[3]) < distance
    A = np.c_[sub[inl, 0], sub[inl, 1], np.ones(inl.sum())]
    coef, *_ = np.linalg.lstsq(A, sub[inl, 2], rcond=None)
    normal = np.array([-coef[0], -coef[1], 1.0])
    scale = np.linalg.norm(normal)
    plane = np.r_[normal / scale, -coef[2] / scale]
    mask = np.abs(xyz @ plane[:3] + plane[3]) < distance
    return plane, mask


def filter_points(points: np.ndarray | None, pc_cfg: dict, seed: int = 0) -> FilterResult:
    if points is None or len(points) == 0:
        empty = np.zeros((0, 4), np.float32)
        return FilterResult(empty, 0, 0, 0, 0, None)
    roi = crop_roi(points, pc_cfg["roi"])
    vox = voxel_downsample(roi, float(pc_cfg["voxel_size"]))
    g = pc_cfg["ground"]
    plane, ground = (None, np.zeros(len(vox), bool))
    if g["enabled"]:
        plane, ground = fit_ground_ransac(vox, g["distance"], g["iterations"], g["max_tilt_deg"], seed)
    return FilterResult(vox[~ground], len(points), len(roi), len(vox), int(ground.sum()), plane)
