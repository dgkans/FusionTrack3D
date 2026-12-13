"""nuScenes adapter on a tiny hand-built table set (no real data needed)."""

import json

import cv2
import numpy as np
import pytest

from fusiontrack3d.datasets.nuscenes import NuScenesDataset
from fusiontrack3d.geometry import invert_transform, make_transform, rot_to_quat, transform_points, yaw_to_rot

R_EGO_FROM_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])


def _write_fake(root, offset_s=0.02, corrupt=False):
    v = root / "v1.0-mini"
    v.mkdir(parents=True)
    (root / "samples/CAM_FRONT").mkdir(parents=True)
    (root / "samples/LIDAR_TOP").mkdir(parents=True)
    T_ego_from_lidar = make_transform(yaw_to_rot(-np.pi / 2), [0.9, 0, 1.8])
    t0 = 1_000_000_000  # microseconds
    tables = {
        "scene": [{"token": "sc", "name": "scene-0103", "description": "fake", "first_sample_token": "s0"}],
        "sample": [{"token": "s0", "timestamp": t0, "prev": "", "next": "s1", "scene_token": "sc"},
                   {"token": "s1", "timestamp": t0 + 500_000, "prev": "s0", "next": "", "scene_token": "sc"}],
        "sensor": [{"token": "cam", "channel": "CAM_FRONT", "modality": "camera"},
                   {"token": "lid", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [
            {"token": "cc", "sensor_token": "cam", "translation": [1.7, 0, 1.5], "rotation": rot_to_quat(R_EGO_FROM_CAM).tolist(),
             "camera_intrinsic": [[100, 0, 80], [0, 100, 45], [0, 0, 1]]},
            {"token": "lc", "sensor_token": "lid", "translation": [0.9, 0, 1.8],
             "rotation": rot_to_quat(yaw_to_rot(-np.pi / 2)).tolist(), "camera_intrinsic": []}],
        "ego_pose": [], "sample_data": [],
        "category": [{"token": "k1", "name": "vehicle.car"}, {"token": "k2", "name": "movable_object.barrier"}],
        "instance": [{"token": "i1", "category_token": "k1"}, {"token": "i2", "category_token": "k2"}],
        "visibility": [{"token": str(i), "level": f"v{i}"} for i in range(1, 5)],
        "sample_annotation": [
            {"token": "a0", "sample_token": "s0", "instance_token": "i1", "translation": [20, 0, 1], "size": [2, 4.5, 1.6],
             "rotation": [1, 0, 0, 0], "visibility_token": "4", "num_lidar_pts": 50, "prev": "", "next": "a1"},
            {"token": "a1", "sample_token": "s1", "instance_token": "i1", "translation": [21, 0, 1], "size": [2, 4.5, 1.6],
             "rotation": [1, 0, 0, 0], "visibility_token": "4", "num_lidar_pts": 50, "prev": "a0", "next": ""},
            {"token": "a2", "sample_token": "s0", "instance_token": "i2", "translation": [15, 3, 0.5], "size": [0.5, 2, 1],
             "rotation": [1, 0, 0, 0], "visibility_token": "4", "num_lidar_pts": 5, "prev": "", "next": ""}],
    }
    for k, (st, ts) in enumerate((("s0", t0), ("s1", t0 + 500_000))):
        ego_x = 5.0 * k * 0.5
        for ch, cal, dt, ego_dx in (("CAM_FRONT", "cc", int(offset_s * 1e6), 0.2), ("LIDAR_TOP", "lc", 0, 0.0)):
            tok = f"{ch}_{k}"
            tables["ego_pose"].append({"token": f"ep_{tok}", "timestamp": ts + dt, "translation": [ego_x + ego_dx, 0, 0],
                                       "rotation": [1, 0, 0, 0]})
            ext = "jpg" if ch == "CAM_FRONT" else "pcd.bin"
            tables["sample_data"].append({"token": tok, "sample_token": st, "ego_pose_token": f"ep_{tok}",
                                          "calibrated_sensor_token": cal, "filename": f"samples/{ch}/{tok}.{ext}",
                                          "timestamp": ts + dt, "is_key_frame": True, "width": 160, "height": 90,
                                          "fileformat": ext, "prev": "", "next": ""})
    for name, rows in tables.items():
        (v / f"{name}.json").write_text(json.dumps(rows))
    cv2.imwrite(str(root / "samples/CAM_FRONT/CAM_FRONT_0.jpg"), np.zeros((90, 160, 3), np.uint8))
    pts_ego = np.array([[10.0, 0, 1.5, 0.3, 0], [12.0, 1.0, 1.0, 0.5, 1]])
    pts_lidar = transform_points(invert_transform(T_ego_from_lidar), pts_ego[:, :3])
    rec = np.c_[pts_lidar, pts_ego[:, 3:]].astype(np.float32)
    # a corrupt file holds 7 floats, which is not a multiple of the 5-float record size
    (rec.ravel()[:7] if corrupt else rec).tofile(root / "samples/LIDAR_TOP/LIDAR_TOP_0.pcd.bin")
    # Second keyframe: image present, LiDAR file absent on disk
    cv2.imwrite(str(root / "samples/CAM_FRONT/CAM_FRONT_1.jpg"), np.zeros((90, 160, 3), np.uint8))


def test_transform_chain_through_world_with_ego_motion(tmp_path):
    _write_fake(tmp_path)
    ds = NuScenesDataset(tmp_path)
    assert ds.sequences("heldout") == ["scene-0103"] and ds.sequences("dev") == []
    f0, f1 = list(ds.frames("scene-0103"))
    assert f0.points_ego.shape == (2, 4) and np.allclose(f0.points_ego[0, :3], [10, 0, 1.5], atol=1e-5)  # lidar->ego via calibrated_sensor
    assert np.isclose(f0.sensor_offset_s, 0.02)
    # Ego moved 0.2 m forward between LiDAR and camera time; camera 1.7 m ahead of ego origin -> depth 8.1 m
    p_cam = transform_points(f0.T_cam_from_ego, f0.points_ego[:1, :3])[0]
    assert np.allclose(p_cam, [0, 0, 8.1], atol=1e-5)
    assert "lidar_missing" in f1.flags and f1.points_ego is None and f1.image is not None


def test_annotations_mapping_velocity_and_2d_box(tmp_path):
    _write_fake(tmp_path)
    ds = NuScenesDataset(tmp_path)
    f0 = next(ds.frames("scene-0103"))
    gts = ds.load_annotations(f0)
    assert [g.label for g in gts] == ["car"]  # unmapped barrier category is skipped
    g = gts[0]
    assert np.allclose(g.center_ego, [20, 0, 1]) and g.visibility == 4
    assert np.allclose(g.velocity_world, [2.0, 0, 0])  # 1 m in 0.5 s
    assert g.box_2d is not None and g.box_2d[0] < 80 < g.box_2d[2]


def test_manifest_and_offset_exclusion(tmp_path):
    _write_fake(tmp_path, offset_s=0.3)
    ds = NuScenesDataset(tmp_path, max_sensor_offset_s=0.1)
    man = ds.manifest()
    assert man["sequences"][0]["split"] == "heldout"
    assert len(man["excluded_frames"]) == 2 and "offset" in man["excluded_frames"][0]["reason"]
    assert list(ds.frames("scene-0103")) == []


def test_corrupt_lidar_and_missing_tables(tmp_path):
    _write_fake(tmp_path, corrupt=True)
    f0 = next(NuScenesDataset(tmp_path).frames("scene-0103"))
    assert "lidar_corrupt" in f0.flags and f0.points_ego is None
    with pytest.raises(FileNotFoundError):
        NuScenesDataset(tmp_path / "nowhere")
