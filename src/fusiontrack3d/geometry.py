"""Rigid-body geometry and pinhole projection.

Conventions (used everywhere in this package):
- A transform ``T_a_from_b`` is a 4x4 homogeneous matrix mapping points expressed in
  frame ``b`` into frame ``a``:  ``p_a = T_a_from_b @ p_b``.  Composition therefore reads
  right-to-left: ``T_a_from_c = T_a_from_b @ T_b_from_c``.
- Quaternions are scalar-first ``(w, x, y, z)`` as in nuScenes.
- Camera optical frame: x right, y down, z forward (depth).
- Ego / world frames: x forward, y left, z up (nuScenes ego convention). Units are meters.
"""

from __future__ import annotations

import numpy as np


def quat_to_rot(q_wxyz: np.ndarray | list[float]) -> np.ndarray:
    """Rotation matrix from a unit quaternion given as (w, x, y, z)."""
    w, x, y, z = np.asarray(q_wxyz, dtype=float) / np.linalg.norm(q_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternion from a rotation matrix (Shepperd's method)."""
    m = np.asarray(R, dtype=float)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def yaw_to_rot(yaw: float) -> np.ndarray:
    """Rotation about +z by ``yaw`` radians."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_transform(rotation: np.ndarray, translation: np.ndarray | list[float]) -> np.ndarray:
    """4x4 transform from a 3x3 rotation (or wxyz quaternion) and a translation."""
    R = np.asarray(rotation, dtype=float)
    if R.shape == (4,):
        R = quat_to_rot(R)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a rigid transform: [R t]^-1 = [R^T, -R^T t]."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (N, 3) array (extra columns are passed through)."""
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return pts.reshape(0, pts.shape[1] if pts.ndim == 2 else 3)
    out = pts.copy()
    out[:, :3] = pts[:, :3] @ T[:3, :3].T + T[:3, 3]
    return out


def project_points(
    K: np.ndarray, T_cam_from_src: np.ndarray, points_src: np.ndarray, image_size: tuple[int, int], min_depth: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points into an image.

    Returns ``(uv, depth, valid)`` where ``uv`` is (N, 2) pixel coordinates, ``depth`` the
    camera-frame z (meters), and ``valid`` marks points in front of the camera (z > min_depth)
    and inside the image ``(width, height)``.
    """
    pts_cam = transform_points(T_cam_from_src, np.asarray(points_src)[:, :3])
    depth = pts_cam[:, 2] if len(pts_cam) else np.zeros(0)
    uv = np.zeros((len(pts_cam), 2))
    front = depth > min_depth
    if front.any():
        proj = pts_cam[front] @ K.T
        uv[front] = proj[:, :2] / proj[:, 2:3]
    w, h = image_size
    valid = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, depth, valid


def box_corners(center: np.ndarray, size_wlh: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """8 corners (8, 3) of a 3D box. ``size_wlh`` = (width, length, height) as in nuScenes,
    with length along the box's local x axis; ``rotation`` is a 3x3 matrix or wxyz quaternion."""
    R = quat_to_rot(rotation) if np.asarray(rotation).shape == (4,) else np.asarray(rotation)
    w, l, h = size_wlh
    x = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    z = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * h / 2
    return (R @ np.vstack([x, y, z])).T + np.asarray(center)


def points_in_box(points: np.ndarray, center: np.ndarray, size_wlh: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Boolean mask of (N, 3) points inside an oriented 3D box."""
    R = quat_to_rot(rotation) if np.asarray(rotation).shape == (4,) else np.asarray(rotation)
    local = (np.asarray(points)[:, :3] - center) @ R
    w, l, h = size_wlh
    return (np.abs(local[:, 0]) <= l / 2) & (np.abs(local[:, 1]) <= w / 2) & (np.abs(local[:, 2]) <= h / 2)


def interpolate_pose(t: float, t0: float, T0: np.ndarray, t1: float, T1: np.ndarray) -> np.ndarray:
    """Interpolate between two rigid poses: linear translation, quaternion slerp rotation."""
    if t1 == t0:
        return T0.copy()
    a = float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
    q0, q1 = rot_to_quat(T0[:3, :3]), rot_to_quat(T1[:3, :3])
    dot = float(np.dot(q0, q1))
    if dot < 0:  # take the short way round
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)
    return make_transform(quat_to_rot(q), (1 - a) * T0[:3, 3] + a * T1[:3, 3])


def iou_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes -> (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
