"""Deterministic synthetic driving fixture for tests and the no-download smoke demo.

It mirrors the nuScenes sensor layout (ego x-forward/y-left/z-up, a LiDAR rotated -90 deg
about z, a forward camera captured slightly after the LiDAR) so the real code path is
exercised. Metrics computed on it are NOT real-dataset performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import zlib

import cv2
import numpy as np

from ..geometry import box_corners, invert_transform, make_transform, transform_points, yaw_to_rot
from ..types import Detection2D, Frame, GroundTruthObject
from .base import Dataset, make_ground_truth, project_box_2d

# Sensor mounting (ego frame). Camera optical axes: x right, y down, z forward.
R_EGO_FROM_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_EGO_FROM_CAM = make_transform(R_EGO_FROM_CAM, [1.7, 0.0, 1.5])
T_EGO_FROM_LIDAR = make_transform(yaw_to_rot(-np.pi / 2), [0.95, 0.0, 1.85])
CLASS_SIZES = {"car": (1.9, 4.5, 1.6), "truck": (2.5, 7.0, 3.0), "pedestrian": (0.6, 0.6, 1.75)}
def stable_seed(*parts: object) -> int:
    """Process-independent seed (Python's built-in str hashing is randomized per process)."""
    return zlib.crc32(repr(parts).encode())


CLASS_COLORS = {"car": (60, 60, 200), "truck": (40, 140, 220), "pedestrian": (40, 180, 60)}


@dataclass
class SimObject:
    instance_id: str
    label: str
    p0: np.ndarray  # world xy at t=0
    velocity: np.ndarray  # world xy m/s

    def state(self, t: float) -> tuple[np.ndarray, float]:
        xy = self.p0 + self.velocity * t
        speed = np.linalg.norm(self.velocity)
        yaw = float(np.arctan2(self.velocity[1], self.velocity[0])) if speed > 0.1 else 0.0
        h = CLASS_SIZES[self.label][2]
        return np.array([xy[0], xy[1], h / 2]), yaw


class SyntheticDataset(Dataset):
    name = "synthetic"
    is_synthetic = True

    def __init__(self, num_frames: int = 20, dt: float = 0.5, seed: int = 0, image_size: tuple[int, int] = (800, 450),
                 camera_delay_s: float = 0.02, ego_speed: float = 5.0) -> None:
        self.num_frames = num_frames
        self.dt = dt
        self.seed = seed
        self.image_size = image_size
        self.camera_delay_s = camera_delay_s
        self.ego_speed = ego_speed
        w, h = image_size
        f = 0.75 * w
        self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        self._split = {"dev": ["syn-000", "syn-001"], "heldout": ["syn-100", "syn-101"]}
        self.timestamp_perturbation_s = 0.0  # robustness experiments: wrong camera pose time

    # ---------------------------------------------------------------- world model
    def _objects(self, sequence_id: str) -> list[SimObject]:
        rng = np.random.default_rng(self.seed + int(sequence_id.split("-")[1]))
        objs = [
            SimObject("car_lead", "car", np.array([18.0, 0.3]), np.array([self.ego_speed + 0.5, 0.0])),
            SimObject("car_left", "car", np.array([28.0, 3.6]), np.array([self.ego_speed - 1.0, 0.0])),
            SimObject("car_oncoming", "car", np.array([70.0, -3.5]), np.array([-6.0, 0.0])),
            SimObject("truck_parked", "truck", np.array([45.0, -6.5]), np.array([0.0, 0.0])),
            # Two pedestrians crossing in opposite directions (their paths cross mid-sequence).
            SimObject("ped_a", "pedestrian", np.array([30.0, -6.0]), np.array([0.0, 1.3])),
            SimObject("ped_b", "pedestrian", np.array([31.0, 6.0]), np.array([0.0, -1.2])),
        ]
        for o in objs:  # small per-sequence variation, still deterministic
            o.p0 = o.p0 + rng.uniform(-1.0, 1.0, 2)
        return objs

    def _ego_pose(self, t: float) -> np.ndarray:
        yaw_rate = 0.01
        yaw = yaw_rate * t
        x = self.ego_speed * t * np.cos(yaw / 2)
        y = self.ego_speed * t * np.sin(yaw / 2)
        return make_transform(yaw_to_rot(yaw), [x, y, 0.0])

    # ---------------------------------------------------------------- Dataset API
    def sequences(self, split: str) -> list[str]:
        if split == "all":
            return self._split["dev"] + self._split["heldout"]
        return list(self._split[split])

    def frames(self, sequence_id: str, max_frames: int | None = None, load_sensors: bool = True) -> Iterator[Frame]:
        n = self.num_frames if max_frames is None else min(self.num_frames, max_frames)
        objs = self._objects(sequence_id)
        for i in range(n):
            yield self._make_frame(sequence_id, i, objs)

    def _make_frame(self, sequence_id: str, i: int, objs: list[SimObject]) -> Frame:
        t_lidar = i * self.dt
        t_cam = t_lidar + self.camera_delay_s
        T_world_from_ego = self._ego_pose(t_lidar)
        T_world_from_ego_cam = self._ego_pose(t_cam)
        # LiDAR-time ego -> world -> camera-time ego -> camera
        T_world_from_ego_cam_used = self._ego_pose(t_cam + self.timestamp_perturbation_s)
        T_cam_from_ego = invert_transform(T_EGO_FROM_CAM) @ invert_transform(T_world_from_ego_cam_used) @ T_world_from_ego
        rng = np.random.default_rng(stable_seed(self.seed, sequence_id, i))
        points_lidar = transform_points(invert_transform(T_EGO_FROM_LIDAR),
                                        self._lidar_points(objs, t_lidar, T_world_from_ego, rng))
        points_ego = transform_points(T_EGO_FROM_LIDAR, points_lidar).astype(np.float32)
        frame = Frame(
            sequence_id=sequence_id, frame_index=i, frame_id=f"{sequence_id}_{i:04d}",
            timestamp=t_lidar, camera_timestamp=t_cam, image_path="<synthetic>", lidar_path="<synthetic>",
            image=None, points_ego=points_ego, K=self.K.copy(), T_cam_from_ego=T_cam_from_ego,
            T_world_from_ego=T_world_from_ego, image_size=self.image_size, is_synthetic=True,
        )
        frame.image = self._render(objs, t_cam, T_world_from_ego_cam)
        return frame

    def _lidar_points(self, objs: list[SimObject], t: float, T_world_from_ego: np.ndarray, rng) -> np.ndarray:
        T_ego_from_world = invert_transform(T_world_from_ego)
        sensor_ego = T_EGO_FROM_LIDAR[:3, 3]
        chunks = []
        # Ground: denser near the sensor, as with a real spinning LiDAR
        r = np.sqrt(rng.uniform(1.0, 60.0**2, 6000))
        az = rng.uniform(-np.pi, np.pi, 6000)
        ground = np.c_[r * np.cos(az), r * np.sin(az), rng.normal(0, 0.03, 6000)]
        chunks.append(ground)
        # Building facades (background clutter) on both sides
        for side in (-14.0, 14.0):
            xs = rng.uniform(-20, 60, 1500)
            chunks.append(np.c_[xs, side + rng.normal(0, 0.05, 1500), rng.uniform(0, 8, 1500)])
        for o in objs:
            center_w, yaw = o.state(t)
            size = np.array(CLASS_SIZES[o.label])
            c_ego = transform_points(T_ego_from_world, center_w[None])[0]
            R_ego = T_ego_from_world[:3, :3] @ yaw_to_rot(yaw)
            rng_dist = np.linalg.norm(c_ego[:2])
            n = int(np.clip(30000 * size[0] * size[2] / max(rng_dist, 1.0) ** 2, 0, 1200))
            if n == 0:
                continue
            # Sample the box surface, keep faces oriented toward the sensor (crude self-occlusion)
            local = rng.uniform(-0.5, 0.5, (n * 3, 3)) * size[[1, 0, 2]]
            face_axis = rng.integers(0, 2, n * 3)  # 0: x faces, 1: y faces
            sign = rng.choice([-1.0, 1.0], n * 3)
            half = size[[1, 0, 2]] / 2
            local[np.arange(n * 3), face_axis] = sign * half[face_axis]
            normals = np.zeros_like(local)
            normals[np.arange(n * 3), face_axis] = sign
            pts = local @ R_ego.T + c_ego
            facing = np.einsum("ij,ij->i", normals @ R_ego.T, sensor_ego - pts) > 0
            pts = pts[facing][:n]
            chunks.append(pts + rng.normal(0, 0.02, pts.shape))
        pts = np.vstack(chunks)
        intensity = rng.uniform(0, 1, (len(pts), 1))
        return np.hstack([pts, intensity])

    def _render(self, objs: list[SimObject], t: float, T_world_from_ego_cam: np.ndarray) -> np.ndarray:
        w, h = self.image_size
        img = np.full((h, w, 3), 200, np.uint8)
        img[h // 2:] = (90, 100, 100)  # ground below the horizon
        T_cam_from_world = invert_transform(T_EGO_FROM_CAM) @ invert_transform(T_world_from_ego_cam)
        items = []
        for o in objs:
            center_w, yaw = o.state(t)
            corners = box_corners(center_w, CLASS_SIZES[o.label][:3], yaw_to_rot(yaw))
            pc = transform_points(T_cam_from_world, corners)
            if (pc[:, 2] <= 0.5).any():
                continue
            uv = (pc @ self.K.T)[:, :2] / pc[:, 2:3]
            items.append((pc[:, 2].mean(), uv, o.label))
        for _, uv, label in sorted(items, key=lambda it: -it[0]):  # painter's algorithm: far first
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(img, hull, CLASS_COLORS[label])
            cv2.polylines(img, [hull], True, (20, 20, 20), 1)
        return img

    def object_states(self, sequence_id: str, t: float) -> list[tuple[SimObject, np.ndarray, float]]:
        return [(o, *o.state(t)) for o in self._objects(sequence_id)]

    def load_annotations(self, frame: Frame) -> list[GroundTruthObject]:
        gts = []
        T_ego_from_world = invert_transform(frame.T_world_from_ego)
        for o, center_w, yaw in self.object_states(frame.sequence_id, frame.timestamp):
            size = np.array(CLASS_SIZES[o.label])
            R = yaw_to_rot(yaw)
            c_ego = transform_points(T_ego_from_world, center_w[None])[0]
            local = (frame.points_ego[:, :3] - c_ego) @ (T_ego_from_world[:3, :3] @ R)
            inside = (np.abs(local[:, 0]) <= size[1] / 2 + 0.1) & (np.abs(local[:, 1]) <= size[0] / 2 + 0.1) & \
                     (np.abs(local[:, 2]) <= size[2] / 2 + 0.1)
            gts.append(make_ground_truth(o.instance_id, o.label, center_w, size, R, frame, visibility=4,
                                         num_lidar_points=int(inside.sum()),
                                         velocity_world=np.r_[o.velocity, 0.0]))
        return gts

    def mock_detections(self, frame: Frame) -> list[Detection2D]:
        """Explicitly synthetic stand-in for a detector: noisy projections of simulated objects
        (10% misses, occasional clutter). Never used on real data."""
        rng = np.random.default_rng(stable_seed("det", self.seed, frame.frame_id))
        T_ego_from_world = invert_transform(frame.T_world_from_ego)
        dets = []
        for o, center_w, yaw in self.object_states(frame.sequence_id, frame.camera_timestamp):
            corners = transform_points(T_ego_from_world, box_corners(center_w, CLASS_SIZES[o.label], yaw_to_rot(yaw)))
            box = project_box_2d(corners, frame.K, frame.T_cam_from_ego, frame.image_size)
            if box is None or rng.random() < 0.10:
                continue
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw * bh < 40:
                continue
            box = box + rng.normal(0, 0.03, 4) * np.array([bw, bh, bw, bh])
            dets.append(Detection2D(frame.frame_id, box, o.label, float(rng.uniform(0.5, 0.95))))
        if rng.random() < 0.3:  # clutter false positive
            x, y = rng.uniform(0, self.image_size[0] - 60), rng.uniform(self.image_size[1] / 2, self.image_size[1] - 60)
            dets.append(Detection2D(frame.frame_id, np.array([x, y, x + 40, y + 50]), "car", float(rng.uniform(0.35, 0.6))))
        return dets

    def manifest(self) -> dict:
        seqs = []
        for split, ids in self._split.items():
            for sid in ids:
                seqs.append({"sequence_id": sid, "split": split, "num_frames": self.num_frames,
                             "time_span_s": (self.num_frames - 1) * self.dt,
                             "camera_offset_s": self.camera_delay_s})
        return {"dataset": "synthetic", "is_synthetic": True, "seed": self.seed, "sequences": seqs,
                "excluded_frames": [], "note": "Synthetic fixture; metrics are not real-dataset performance."}
