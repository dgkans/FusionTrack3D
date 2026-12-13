"""Typed records passed between pipeline stages.

Frames carry sensor data only. Ground truth lives in ``GroundTruthObject`` records that are
returned exclusively by ``Dataset.load_annotations`` and consumed only by the evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Frame:
    """One time-associated camera + LiDAR keyframe.

    ``points_ego``: (N, 4) float32 [x, y, z, intensity] in the ego frame at the LiDAR timestamp
    (x forward, y left, z up, meters). ``T_world_from_ego``: ego pose at the LiDAR timestamp.
    ``T_cam_from_ego``: maps LiDAR-time ego coordinates into the camera optical frame at the
    camera timestamp (composed through the world frame, so ego motion between the two sensor
    timestamps is compensated). ``K``: 3x3 camera intrinsics.
    """

    sequence_id: str
    frame_index: int
    frame_id: str
    timestamp: float  # LiDAR timestamp, seconds
    camera_timestamp: float
    image_path: str
    lidar_path: str
    image: np.ndarray | None  # HxWx3 BGR uint8, None if camera missing
    points_ego: np.ndarray | None  # None if LiDAR missing
    K: np.ndarray
    T_cam_from_ego: np.ndarray
    T_world_from_ego: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    is_synthetic: bool = False
    flags: list[str] = field(default_factory=list)

    @property
    def sensor_offset_s(self) -> float:
        return self.camera_timestamp - self.timestamp


@dataclass
class Detection2D:
    frame_id: str
    box: np.ndarray  # xyxy, original-image pixels
    label: str  # dataset-level class name (car, truck, bus, pedestrian)
    score: float
    source_class_id: int = -1


@dataclass
class FusedMeasurement:
    """3D position estimate for one 2D detection.

    ``position_ego`` is an estimated object center in the LiDAR-time ego frame (visible-surface
    centroid pushed along the viewing ray by a class-size prior); ``surface_ego`` is the raw
    visible-surface centroid. Both are None when ``status`` != "ok".
    """

    detection: Detection2D
    status: str  # ok | no_lidar | too_few_points | ambiguous_depth
    num_points: int
    position_ego: np.ndarray | None = None
    surface_ego: np.ndarray | None = None
    position_world: np.ndarray | None = None
    covariance: np.ndarray | None = None  # 3x3, world frame, m^2
    depth: float | None = None


@dataclass
class TrackState:
    """Per-frame output of a tracker (one row of the track export)."""

    sequence_id: str
    frame_id: str
    timestamp: float
    track_id: int
    label: str
    status: str  # tentative | confirmed | lost
    source: str  # measured (updated this frame) | predicted (coasting, no measurement)
    box: np.ndarray | None  # associated 2D box (measured only)
    score: float
    position_world: np.ndarray | None = None
    velocity_world: np.ndarray | None = None
    position_ego: np.ndarray | None = None
    hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        def lst(a: np.ndarray | None) -> list[float] | None:
            return None if a is None else [round(float(v), 4) for v in a]

        return {
            "sequence_id": self.sequence_id,
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 6),
            "track_id": self.track_id,
            "label": self.label,
            "status": self.status,
            "source": self.source,
            "box": lst(self.box),
            "score": round(float(self.score), 4),
            "position_world": lst(self.position_world),
            "velocity_world": lst(self.velocity_world),
            "position_ego": lst(self.position_ego),
            "hits": self.hits,
        }


@dataclass
class GroundTruthObject:
    """Evaluator-only annotation. ``center_ego`` is the 3D box center in the LiDAR-time ego frame."""

    instance_id: str
    label: str  # evaluated class or "ignore"
    center_world: np.ndarray
    center_ego: np.ndarray
    size_wlh: np.ndarray
    rotation_world: np.ndarray  # 3x3
    box_2d: np.ndarray | None  # projected-corner bounding rectangle clipped to image, xyxy
    visibility: int  # 1..4 nuScenes visibility bins (4 = most visible)
    num_lidar_points: int
    velocity_world: np.ndarray | None = None
