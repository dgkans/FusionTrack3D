"""YAML configuration: defaults, deep merge, CLI overrides and validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

BACKENDS = ("onnx-cpu", "onnx-coreml", "torch-cpu", "torch-mps", "synthetic-mock")

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "dataset": {
        "name": "nuscenes",
        "root": "data/nuscenes",
        "version": "v1.0-mini",
        "split": "heldout",
        "sequences": [],
        "max_frames": None,
        "max_sensor_offset_s": 0.1,
        "synthetic": {"num_frames": 20, "dt": 0.5},
    },
    "detector": {
        "backend": "onnx-cpu",
        "model_pt": "models/yolo11n.pt",
        "model_onnx": "models/yolo11n.onnx",
        "imgsz": 640,
        "conf_threshold": 0.10,
        "nms_iou": 0.45,
        # COCO name -> dataset class. Classes not listed are dropped (reported as exclusions).
        "class_map": {"person": "pedestrian", "car": "car", "truck": "truck", "bus": "bus"},
        "threads": 0,
    },
    "pointcloud": {
        "roi": {"x": [-5.0, 80.0], "y": [-40.0, 40.0], "z": [-1.0, 4.0]},
        "voxel_size": 0.0,
        "ground": {"enabled": True, "distance": 0.2, "iterations": 150, "max_tilt_deg": 10.0},
    },
    "fusion": {
        "method": "robust",
        "min_score": 0.35,
        "box_shrink": 0.1,
        "min_points": 3,
        "depth_gap_m": 1.0,
        "depth_gap_rel": 0.05,
        "mad_k": 3.0,
        "center_offset_m": {"car": 1.0, "truck": 1.5, "bus": 1.5, "pedestrian": 0.15},
        "sigma_floor_m": 0.3,
    },
    "tracking": {
        "min_hits": 2,
        "max_age_s": 1.6,
        "gate_chi2": 13.8,
        "max_distance_m": 5.0,
        "accel_std": {"xy": 3.0, "z": 0.3},
        "init_velocity_std": 6.0,
        "iou_tracker": {"iou_threshold": 0.3},
    },
    "evaluation": {
        "max_range_m": 50.0,
        "min_visibility": 2,
        "min_lidar_points": 1,
        "iou_threshold": 0.5,
        "center_distance_m": 2.0,
        "include_predicted": False,
    },
    "robustness": {
        "point_dropout": 0.5,
        "point_noise_std_m": 0.10,
        "lidar_missing_prob": 0.3,
        "detection_drop_prob": 0.3,
        "calib_yaw_deg": 1.0,
        "calib_translation_m": 0.10,
        "timestamp_offset_s": 0.05,
    },
    "output": {"dir": "artifacts/runs", "video": True, "video_fps": 2.0, "save_frames": False},
}


class ConfigError(ValueError):
    pass


def deep_merge(base: dict, override: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key not in base:
            raise ConfigError(f"Unknown config key '{path}{key}'")
        if isinstance(base[key], dict) and key not in ("class_map", "center_offset_m"):
            if not isinstance(value, dict):
                raise ConfigError(f"Config key '{path}{key}' must be a mapping")
            out[key] = deep_merge(base[key], value, f"{path}{key}.")
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None, overrides: dict | None = None) -> dict:
    user: dict = {}
    if path:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"Config file not found: {p}")
        user = yaml.safe_load(p.read_text()) or {}
    cfg = deep_merge(DEFAULTS, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    d = cfg["dataset"]
    if d["name"] not in ("nuscenes", "synthetic"):
        raise ConfigError(f"dataset.name must be nuscenes or synthetic, got {d['name']!r}")
    if d["split"] not in ("dev", "heldout", "all"):
        raise ConfigError("dataset.split must be dev, heldout or all")
    if d["max_frames"] is not None and int(d["max_frames"]) < 1:
        raise ConfigError("dataset.max_frames must be >= 1 or null")
    b = cfg["detector"]["backend"]
    if b not in BACKENDS:
        raise ConfigError(f"detector.backend must be one of {BACKENDS}, got {b!r}")
    if b == "synthetic-mock" and d["name"] != "synthetic":
        raise ConfigError("The synthetic-mock detector may only be used with the synthetic dataset")
    if d["name"] == "synthetic" and b != "synthetic-mock":
        raise ConfigError("The synthetic dataset renders flat polygons; use detector.backend: synthetic-mock")
    if cfg["fusion"]["method"] not in ("robust", "naive"):
        raise ConfigError("fusion.method must be robust or naive")
    for key in ("x", "y", "z"):
        lo, hi = cfg["pointcloud"]["roi"][key]
        if lo >= hi:
            raise ConfigError(f"pointcloud.roi.{key} must be [low, high]")
    if not 0 < cfg["detector"]["conf_threshold"] <= cfg["fusion"]["min_score"]:
        raise ConfigError("Require 0 < detector.conf_threshold <= fusion.min_score")
    if cfg["tracking"]["min_hits"] < 1:
        raise ConfigError("tracking.min_hits must be >= 1")


def dump_config(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)
