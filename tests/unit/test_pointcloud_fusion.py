import numpy as np

from fusiontrack3d.config import DEFAULTS
from fusiontrack3d.fusion import Fuser, depth_clusters, mad_inliers, select_foreground
from fusiontrack3d.geometry import invert_transform, make_transform
from fusiontrack3d.pointcloud import crop_roi, filter_points, fit_ground_ransac, voxel_downsample
from fusiontrack3d.types import Detection2D, Frame

R_EGO_FROM_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])


def test_roi_and_voxel():
    pts = np.array([[1, 0, 0, 0], [100, 0, 0, 0], [1.01, 0.01, 0.01, 0], [1, 0, 10, 0]], float)
    roi = crop_roi(pts, {"x": [0, 50], "y": [-5, 5], "z": [-1, 4]})
    assert len(roi) == 2
    assert len(voxel_downsample(roi, 0.1)) == 1


def test_ransac_removes_tilted_ground_keeps_object_and_low_obstacle():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 40, (3000, 2))
    ground = np.c_[xy, 0.02 * xy[:, 0] + rng.normal(0, 0.02, 3000)]  # gentle slope
    car = np.c_[rng.uniform(10, 14, 300), rng.uniform(-1, 1, 300), rng.uniform(0.6, 1.5, 300)]  # body starts above the 0.2 m ground band
    curb = np.c_[rng.uniform(5, 6, 50), rng.uniform(3, 3.1, 50), 0.02 * 5.5 + 0.45 + rng.normal(0, 0.01, 50)]
    pts = np.vstack([ground, car, curb])
    plane, mask = fit_ground_ransac(pts, 0.2, 100, 10, seed=0)
    assert mask[:3000].mean() > 0.95
    assert not mask[3000:3300].any()  # object points survive
    assert not mask[3300:].any()  # a 45 cm obstacle is not ground
    assert plane[2] > 0.99


def test_filter_points_empty_and_none():
    cfg = DEFAULTS["pointcloud"]
    assert filter_points(None, cfg).points.shape == (0, 4)
    assert filter_points(np.zeros((0, 4)), cfg).num_raw == 0


def test_depth_clusters_and_foreground_selection():
    d = np.r_[np.full(3, 5.0), np.linspace(10, 11, 40), np.linspace(25, 26, 80)]
    cl = depth_clusters(d, 1.0, 0.05)
    assert [len(c) for c in cl] == [3, 40, 80]
    sel = select_foreground(d, 1.0, 0.05, 3)
    # the 3-point pole is too small (<30% of the largest), the object at 10 m wins over the background
    assert np.allclose(np.sort(d[sel])[[0, -1]], [10, 11])


def test_mad_inliers_rejects_outliers():
    v = np.r_[np.random.default_rng(0).normal(10, 0.1, 50), 30.0]
    assert mad_inliers(v, 3.0).sum() == 50


def _frame(points_ego):
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    T_cam_from_ego = invert_transform(make_transform(R_EGO_FROM_CAM, [0, 0, 1.5]))
    return Frame("s", 0, "f0", 0.0, 0.0, "", "", np.zeros((900, 1600, 3), np.uint8), points_ego, K, T_cam_from_ego,
                 np.eye(4), (1600, 900))


def _box_of(frame, pts):
    from fusiontrack3d.geometry import project_points

    uv, _, _ = project_points(frame.K, frame.T_cam_from_ego, pts, frame.image_size)
    return np.r_[uv.min(0) - 5, uv.max(0) + 5]


def test_robust_fusion_resolves_occlusion_and_overlap():
    rng = np.random.default_rng(0)
    near = np.c_[rng.uniform(9.8, 10.2, 200), rng.uniform(-0.5, 0.5, 200), rng.uniform(0.2, 1.6, 200)]  # ped-ish
    far = np.c_[rng.uniform(19.8, 20.5, 400), rng.uniform(-0.5, 2.5, 400), rng.uniform(0.2, 1.6, 400)]  # car behind
    frame = _frame(np.c_[np.vstack([near, far]), np.zeros(600)])
    det_near = Detection2D("f0", _box_of(frame, near), "pedestrian", 0.9)
    det_far = Detection2D("f0", _box_of(frame, far), "car", 0.8)
    cfg = dict(DEFAULTS["fusion"], center_offset_m={"car": 0.0, "pedestrian": 0.0})
    out = Fuser(cfg).fuse(frame, [det_far, det_near], frame.points_ego)
    assert [m.status for m in out] == ["ok", "ok"]
    far_m, near_m = out
    assert abs(near_m.surface_ego[0] - 10.0) < 0.3
    assert abs(far_m.surface_ego[0] - 20.15) < 0.4  # not pulled toward the occluder
    naive = Fuser(cfg).fuse(frame, [det_far, det_near], frame.points_ego, method="naive")
    assert naive[0].num_points > far_m.num_points  # baseline also counts the occluder's points


def test_fusion_insufficient_evidence_and_missing_lidar():
    frame = _frame(np.array([[10.0, 0, 1, 0]]))
    det = Detection2D("f0", np.array([700, 300, 900, 500.0]), "car", 0.9)
    f = Fuser(DEFAULTS["fusion"])
    assert f.fuse(frame, [det], frame.points_ego)[0].status == "too_few_points"
    assert f.fuse(frame, [det], None)[0].status == "no_lidar"
    low = Detection2D("f0", np.array([700, 300, 900, 500.0]), "car", 0.1)
    assert f.fuse(frame, [low], frame.points_ego) == []  # below min_score is not fused


def test_center_offset_pushes_along_ray():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(9.95, 10.05, 100), rng.uniform(-0.5, 0.5, 100), rng.uniform(0.2, 1.4, 100), np.zeros(100)]
    frame = _frame(pts)
    det = Detection2D("f0", _box_of(frame, pts[:, :3]), "car", 0.9)
    m = Fuser(dict(DEFAULTS["fusion"], center_offset_m={"car": 1.0})).fuse(frame, [det], pts)[0]
    assert np.isclose(m.position_ego[0] - m.surface_ego[0], 1.0, atol=0.02)
    assert np.allclose(m.covariance, m.covariance.T) and np.all(np.linalg.eigvalsh(m.covariance) > 0)
