"""Dataset interface shared by the nuScenes adapter and the synthetic fixture."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

import numpy as np

from ..geometry import box_corners, invert_transform, transform_points
from ..types import Frame, GroundTruthObject


class Dataset(ABC):
    name: str = "base"
    is_synthetic: bool = False

    @abstractmethod
    def sequences(self, split: str) -> list[str]:
        """Sequence IDs of a split ("dev" or "heldout")."""

    @abstractmethod
    def frames(self, sequence_id: str, max_frames: int | None = None, load_sensors: bool = True) -> Iterator[Frame]:
        """Stream frames of one sequence in timestamp order (never preloads the whole set).
        ``load_sensors=False`` yields metadata/poses only (used by the evaluator)."""

    @abstractmethod
    def load_annotations(self, frame: Frame) -> list[GroundTruthObject]:
        """Ground truth for a frame. Must be called only by evaluation code."""

    @abstractmethod
    def manifest(self) -> dict:
        """Deterministic description of sequences, frames, sensors and exclusions."""


def project_box_2d(
    corners_ego: np.ndarray, K: np.ndarray, T_cam_from_ego: np.ndarray, image_size: tuple[int, int]
) -> np.ndarray | None:
    """Axis-aligned image rectangle around the projected 3D box corners, clipped to the image.

    This over-approximates a tight 2D box (corners of a 3D box rarely touch the object
    silhouette); the evaluator documents that approximation. Returns None if the box is
    behind the camera or fully outside the image.
    """
    pts = transform_points(T_cam_from_ego, corners_ego)
    front = pts[:, 2] > 0.1
    if front.sum() < 1:
        return None
    if not front.all():
        # Corners behind the camera project to nonsense; only keep the box when its center is in front
        if np.mean(pts[:, 2]) <= 0.5:
            return None
        pts = pts[front]
    uv = (pts @ K.T)[:, :2] / pts[:, 2:3]
    w, h = image_size
    x1, y1 = np.clip(uv.min(0), [0, 0], [w, h])
    x2, y2 = np.clip(uv.max(0), [0, 0], [w, h])
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return np.array([x1, y1, x2, y2])


def make_ground_truth(
    instance_id: str,
    label: str,
    center_world: np.ndarray,
    size_wlh: np.ndarray,
    rotation_world: np.ndarray,
    frame: Frame,
    visibility: int,
    num_lidar_points: int,
    velocity_world: np.ndarray | None = None,
) -> GroundTruthObject:
    T_ego_from_world = invert_transform(frame.T_world_from_ego)
    center_ego = transform_points(T_ego_from_world, center_world[None])[0]
    corners_world = box_corners(center_world, size_wlh, rotation_world)
    corners_ego = transform_points(T_ego_from_world, corners_world)
    box2d = project_box_2d(corners_ego, frame.K, frame.T_cam_from_ego, frame.image_size)
    return GroundTruthObject(
        instance_id=instance_id,
        label=label,
        center_world=np.asarray(center_world, float),
        center_ego=center_ego,
        size_wlh=np.asarray(size_wlh, float),
        rotation_world=np.asarray(rotation_world, float),
        box_2d=box2d,
        visibility=visibility,
        num_lidar_points=num_lidar_points,
        velocity_world=velocity_world,
    )
