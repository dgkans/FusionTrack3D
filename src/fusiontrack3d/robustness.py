"""Seeded, software-only sensor degradations (not real weather or hardware failures)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import make_transform
from .types import Detection2D, Frame

SCENARIOS = ("clean", "point_dropout", "point_noise", "lidar_missing", "detection_drop", "calib_rotation",
             "calib_translation", "timestamp_offset")


@dataclass
class Perturbation:
    scenario: str
    params: dict
    seed: int = 0

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {self.scenario}; choose from {SCENARIOS}")
        self.rng = np.random.default_rng(self.seed)

    def configure_dataset(self, dataset) -> None:
        dataset.timestamp_perturbation_s = self.params["timestamp_offset_s"] if self.scenario == "timestamp_offset" else 0.0

    def apply_frame(self, frame: Frame) -> Frame:
        p, s = self.params, self.scenario
        pts = frame.points_ego
        if s == "point_dropout" and pts is not None:
            frame.points_ego = pts[self.rng.random(len(pts)) >= p["point_dropout"]]
        elif s == "point_noise" and pts is not None:
            noisy = pts.copy()
            noisy[:, :3] += self.rng.normal(0, p["point_noise_std_m"], (len(pts), 3)).astype(pts.dtype)
            frame.points_ego = noisy
        elif s == "lidar_missing" and self.rng.random() < p["lidar_missing_prob"]:
            frame.points_ego = None
            frame.flags.append("lidar_missing")
        elif s == "calib_rotation":
            # Rotate the camera about its own vertical (optical y) axis: a yaw miscalibration
            a = np.deg2rad(p["calib_yaw_deg"])
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            frame.T_cam_from_ego = make_transform(R, [0, 0, 0]) @ frame.T_cam_from_ego
        elif s == "calib_translation":
            frame.T_cam_from_ego = make_transform(np.eye(3), [p["calib_translation_m"], 0, 0]) @ frame.T_cam_from_ego
        return frame

    def apply_detections(self, dets: list[Detection2D]) -> list[Detection2D]:
        if self.scenario != "detection_drop":
            return dets
        keep = self.rng.random(len(dets)) >= self.params["detection_drop_prob"]
        return [d for d, k in zip(dets, keep) if k]

    def describe(self) -> dict:
        keys = {"point_dropout": ["point_dropout"], "point_noise": ["point_noise_std_m"],
                "lidar_missing": ["lidar_missing_prob"], "detection_drop": ["detection_drop_prob"],
                "calib_rotation": ["calib_yaw_deg"], "calib_translation": ["calib_translation_m"],
                "timestamp_offset": ["timestamp_offset_s"]}.get(self.scenario, [])
        return {"scenario": self.scenario, "seed": self.seed, **{k: self.params[k] for k in keys}}
