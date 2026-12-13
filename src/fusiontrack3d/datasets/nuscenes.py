"""nuScenes (v1.0-mini) adapter: CAM_FRONT + LIDAR_TOP keyframes, poses and calibration.

Reads the official JSON tables directly (no devkit dependency). Coordinate chain for a
LiDAR point:  lidar --calibrated_sensor--> ego(t_lidar) --ego_pose--> world
--ego_pose(t_cam)^-1--> ego(t_cam) --calibrated_sensor(cam)^-1--> camera.
Timestamps in the tables are microseconds; we expose seconds.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..geometry import interpolate_pose, invert_transform, make_transform, quat_to_rot, transform_points
from ..types import Frame, GroundTruthObject
from .base import Dataset, make_ground_truth

# Official v1.0-mini split (nuscenes-devkit: nuscenes/utils/splits.py, mini_train / mini_val).
MINI_TRAIN = ["scene-0061", "scene-0553", "scene-0655", "scene-0757", "scene-0796", "scene-1077", "scene-1094", "scene-1100"]
MINI_VAL = ["scene-0103", "scene-0916"]

REQUIRED_TABLES = ["scene", "sample", "sample_data", "calibrated_sensor", "sensor", "ego_pose",
                   "sample_annotation", "instance", "category", "visibility"]


def default_category_map() -> dict[str, str]:
    return {
        "vehicle.car": "car",
        "vehicle.truck": "truck",
        "vehicle.bus.rigid": "bus",
        "vehicle.bus.bendy": "bus",
        "human.pedestrian.adult": "pedestrian",
        "human.pedestrian.child": "pedestrian",
        "human.pedestrian.construction_worker": "pedestrian",
        "human.pedestrian.police_officer": "pedestrian",
        # Objects a COCO detector may legitimately fire on but that we do not evaluate:
        "vehicle.construction": "ignore",
        "vehicle.emergency.ambulance": "ignore",
        "vehicle.emergency.police": "ignore",
        "vehicle.trailer": "ignore",
        "vehicle.bicycle": "ignore",
        "vehicle.motorcycle": "ignore",
        "human.pedestrian.personal_mobility": "ignore",
        "human.pedestrian.stroller": "ignore",
        "human.pedestrian.wheelchair": "ignore",
    }


class NuScenesDataset(Dataset):
    name = "nuscenes"
    is_synthetic = False

    def __init__(self, root: str | Path, version: str = "v1.0-mini", camera: str = "CAM_FRONT",
                 lidar: str = "LIDAR_TOP", max_sensor_offset_s: float = 0.1,
                 category_map: dict[str, str] | None = None) -> None:
        self.root = Path(root)
        self.version = version
        self.camera = camera
        self.lidar = lidar
        self.max_sensor_offset_s = max_sensor_offset_s
        self.category_map = category_map or default_category_map()
        table_dir = self.root / version
        if not table_dir.is_dir():
            raise FileNotFoundError(
                f"nuScenes tables not found at {table_dir}. Run `python scripts/prepare_data.py --tgz data/v1.0-mini.tgz` "
                "after downloading v1.0-mini from https://www.nuscenes.org/nuscenes#download")
        missing = [t for t in REQUIRED_TABLES if not (table_dir / f"{t}.json").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing nuScenes tables in {table_dir}: {missing}")
        t = {name: self._load(table_dir / f"{name}.json") for name in REQUIRED_TABLES}
        self.scenes = {s["name"]: s for s in t["scene"]}
        self.sample = {r["token"]: r for r in t["sample"]}
        self.sample_data = {r["token"]: r for r in t["sample_data"]}
        self.calib = {r["token"]: r for r in t["calibrated_sensor"]}
        self.sensor = {r["token"]: r for r in t["sensor"]}
        self.ego_pose = {r["token"]: r for r in t["ego_pose"]}
        self.ann = {r["token"]: r for r in t["sample_annotation"]}
        self.instance = {r["token"]: r for r in t["instance"]}
        self.category = {r["token"]: r for r in t["category"]}
        self.visibility = {r["token"]: r for r in t["visibility"]}

        self._key_sd: dict[tuple[str, str], dict] = {}
        self._sd_by_sample: dict[str, list[dict]] = defaultdict(list)
        for sd in t["sample_data"]:
            channel = self.sensor[self.calib[sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            sd["_channel"] = channel
            self._sd_by_sample[sd["sample_token"]].append(sd)
            if sd["is_key_frame"]:
                self._key_sd[(sd["sample_token"], channel)] = sd
        self._ann_by_sample: dict[str, list[dict]] = defaultdict(list)
        for a in t["sample_annotation"]:
            self._ann_by_sample[a["sample_token"]].append(a)
        self.timestamp_perturbation_s = 0.0  # used only by robustness experiments

    @staticmethod
    def _load(path: Path) -> list[dict]:
        with open(path) as f:
            return json.load(f)

    # ---------------------------------------------------------------- helpers
    def _pose(self, sd: dict) -> np.ndarray:
        p = self.ego_pose[sd["ego_pose_token"]]
        return make_transform(quat_to_rot(p["rotation"]), p["translation"])

    def _calib(self, sd: dict) -> dict:
        return self.calib[sd["calibrated_sensor_token"]]

    def _sample_tokens(self, scene_name: str) -> list[str]:
        tokens, tok = [], self.scenes[scene_name]["first_sample_token"]
        while tok:
            tokens.append(tok)
            tok = self.sample[tok]["next"]
        return tokens

    def scene_pose_track(self, scene_name: str) -> tuple[np.ndarray, list[np.ndarray]]:
        """All ego poses recorded for a scene (every sensor message), sorted by time."""
        sds = [sd for st in self._sample_tokens(scene_name) for sd in self._sd_by_sample[st]]
        poses = {sd["ego_pose_token"]: sd for sd in sds}
        # sort on time only: equal timestamps occur and the 4x4 matrices cannot be compared
        items = sorted(((self.ego_pose[k]["timestamp"] * 1e-6, self._pose(v)) for k, v in poses.items()), key=lambda it: it[0])
        return np.array([i[0] for i in items]), [i[1] for i in items]

    def _pose_at(self, times: np.ndarray, poses: list[np.ndarray], t: float) -> np.ndarray:
        j = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
        return interpolate_pose(t, times[j - 1], poses[j - 1], times[j], poses[j])

    # ---------------------------------------------------------------- Dataset API
    def sequences(self, split: str) -> list[str]:
        ids = {"dev": MINI_TRAIN, "heldout": MINI_VAL, "all": MINI_TRAIN + MINI_VAL}[split]
        return [s for s in ids if s in self.scenes]

    def frame_records(self, scene_name: str) -> list[dict]:
        """Lightweight per-keyframe metadata (no image/LiDAR loading)."""
        recs = []
        for i, st in enumerate(self._sample_tokens(scene_name)):
            cam = self._key_sd.get((st, self.camera))
            lid = self._key_sd.get((st, self.lidar))
            rec = {"index": i, "sample_token": st, "timestamp": self.sample[st]["timestamp"] * 1e-6}
            if cam is None or lid is None:
                rec["excluded"] = "missing camera or lidar sample_data"
                recs.append(rec)
                continue
            rec.update({
                "camera_file": cam["filename"], "lidar_file": lid["filename"],
                "camera_timestamp": cam["timestamp"] * 1e-6, "lidar_timestamp": lid["timestamp"] * 1e-6,
                "camera_exists": (self.root / cam["filename"]).is_file(),
                "lidar_exists": (self.root / lid["filename"]).is_file(),
                "num_annotations": len(self._ann_by_sample[st]),
            })
            rec["sensor_offset_s"] = rec["camera_timestamp"] - rec["lidar_timestamp"]
            if abs(rec["sensor_offset_s"]) > self.max_sensor_offset_s:
                rec["excluded"] = f"camera-lidar offset {rec['sensor_offset_s']:.3f}s > {self.max_sensor_offset_s}s"
            elif not (rec["camera_exists"] and rec["lidar_exists"]):
                rec["excluded"] = "file missing on disk"
            recs.append(rec)
        return recs

    def frames(self, sequence_id: str, max_frames: int | None = None, load_sensors: bool = True) -> Iterator[Frame]:
        times, poses = self.scene_pose_track(sequence_id)
        n = 0
        for rec in self.frame_records(sequence_id):
            if max_frames is not None and n >= max_frames:
                return
            if "excluded" in rec and rec["excluded"] != "file missing on disk":
                continue
            yield self._load_frame(sequence_id, rec, times, poses, load_sensors)
            n += 1

    def _load_frame(self, scene: str, rec: dict, times: np.ndarray, poses: list[np.ndarray], load_sensors: bool = True) -> Frame:
        st = rec["sample_token"]
        cam_sd, lid_sd = self._key_sd[(st, self.camera)], self._key_sd[(st, self.lidar)]
        cam_cal, lid_cal = self._calib(cam_sd), self._calib(lid_sd)
        T_ego_from_cam = make_transform(quat_to_rot(cam_cal["rotation"]), cam_cal["translation"])
        T_ego_from_lidar = make_transform(quat_to_rot(lid_cal["rotation"]), lid_cal["translation"])
        T_world_from_ego = self._pose(lid_sd)
        if self.timestamp_perturbation_s:
            T_world_from_ego_cam = self._pose_at(times, poses, rec["camera_timestamp"] + self.timestamp_perturbation_s)
        else:
            T_world_from_ego_cam = self._pose(cam_sd)
        T_cam_from_ego = invert_transform(T_ego_from_cam) @ invert_transform(T_world_from_ego_cam) @ T_world_from_ego
        flags: list[str] = []

        image, points = None, None
        if load_sensors:
            image = cv2.imread(str(self.root / cam_sd["filename"]), cv2.IMREAD_COLOR) if rec["camera_exists"] else None
            if image is None:
                flags.append("camera_missing")
            points = self._load_lidar(self.root / lid_sd["filename"], flags) if rec["lidar_exists"] else None
            if points is None and "lidar_corrupt" not in flags:
                flags.append("lidar_missing")
        else:
            flags.append("sensors_not_loaded")
        points_ego = None if points is None else transform_points(T_ego_from_lidar, points).astype(np.float32)
        w, h = cam_sd.get("width") or 1600, cam_sd.get("height") or 900
        if image is not None and (image.shape[1], image.shape[0]) != (w, h):
            flags.append("image_size_mismatch")
            w, h = image.shape[1], image.shape[0]
        return Frame(
            sequence_id=scene, frame_index=rec["index"], frame_id=st, timestamp=rec["lidar_timestamp"],
            camera_timestamp=rec["camera_timestamp"], image_path=str(self.root / cam_sd["filename"]),
            lidar_path=str(self.root / lid_sd["filename"]), image=image, points_ego=points_ego,
            K=np.array(cam_cal["camera_intrinsic"], dtype=float), T_cam_from_ego=T_cam_from_ego,
            T_world_from_ego=T_world_from_ego, image_size=(int(w), int(h)), is_synthetic=False, flags=flags,
        )

    @staticmethod
    def _load_lidar(path: Path, flags: list[str]) -> np.ndarray | None:
        """Read a .pcd.bin scan: float32 records of (x, y, z, intensity, ring index)."""
        raw = np.fromfile(path, dtype=np.float32)
        if raw.size == 0 or raw.size % 5 != 0:
            flags.append("lidar_corrupt")
            return None
        pts = raw.reshape(-1, 5)[:, :4]
        finite = np.isfinite(pts).all(axis=1)
        if not finite.all():
            flags.append(f"lidar_nonfinite_{int((~finite).sum())}")
        return pts[finite]

    def load_annotations(self, frame: Frame) -> list[GroundTruthObject]:
        gts = []
        sample_ts = self.sample[frame.frame_id]["timestamp"] * 1e-6
        for a in self._ann_by_sample[frame.frame_id]:
            cat = self.category[self.instance[a["instance_token"]]["category_token"]]["name"]
            label = self.category_map.get(cat)
            if label is None:
                continue
            gts.append(make_ground_truth(
                a["instance_token"], label, np.array(a["translation"]), np.array(a["size"]),
                quat_to_rot(a["rotation"]), frame,
                visibility=int(a["visibility_token"]) if a["visibility_token"] else 0,
                num_lidar_points=int(a["num_lidar_pts"]), velocity_world=self._velocity(a, sample_ts)))
        return gts

    def _velocity(self, a: dict, t: float) -> np.ndarray | None:
        """Central finite difference over neighboring annotations of the same instance (devkit-style)."""
        prev = self.ann.get(a["prev"]) if a["prev"] else None
        nxt = self.ann.get(a["next"]) if a["next"] else None
        first, last = prev or a, nxt or a
        if first is last:
            return None
        t0 = self.sample[first["sample_token"]]["timestamp"] * 1e-6
        t1 = self.sample[last["sample_token"]]["timestamp"] * 1e-6
        if t1 - t0 <= 0 or t1 - t0 > 1.5:
            return None
        return (np.array(last["translation"]) - np.array(first["translation"])) / (t1 - t0)

    def manifest(self) -> dict:
        seqs, excluded = [], []
        for split, names in (("dev", MINI_TRAIN), ("heldout", MINI_VAL)):
            for name in names:
                if name not in self.scenes:
                    continue
                recs = self.frame_records(name)
                ok = [r for r in recs if "excluded" not in r]
                excluded += [{"sequence_id": name, "index": r["index"], "reason": r["excluded"]} for r in recs if "excluded" in r]
                cls = defaultdict(int)
                for r in recs:
                    for a in self._ann_by_sample[r["sample_token"]]:
                        cat = self.category[self.instance[a["instance_token"]]["category_token"]]["name"]
                        cls[self.category_map.get(cat, "unmapped")] += 1
                offs = [abs(r["sensor_offset_s"]) for r in recs if "sensor_offset_s" in r]
                seqs.append({
                    "sequence_id": name, "split": split, "description": self.scenes[name]["description"],
                    "num_keyframes": len(recs), "num_usable": len(ok),
                    "time_span_s": round(recs[-1]["timestamp"] - recs[0]["timestamp"], 3) if recs else 0.0,
                    "camera_lidar_offset_s": {"max_abs": round(max(offs), 4), "mean_abs": round(float(np.mean(offs)), 4)} if offs else None,
                    "annotation_class_counts": dict(sorted(cls.items())),
                    "frames": [{k: r.get(k) for k in ("index", "sample_token", "lidar_timestamp", "camera_timestamp",
                                                        "camera_file", "lidar_file", "num_annotations")} for r in recs],
                })
        return {"dataset": "nuscenes", "version": self.version, "is_synthetic": False, "root": str(self.root),
                "camera": self.camera, "lidar": self.lidar, "split_source": "official mini_train (dev) / mini_val (heldout)",
                "sequences": seqs, "excluded_frames": excluded}
