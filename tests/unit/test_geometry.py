import numpy as np
import pytest

from fusiontrack3d.geometry import (box_corners, interpolate_pose, invert_transform, iou_2d, make_transform,
                                    points_in_box, project_points, quat_to_rot, rot_to_quat, transform_points,
                                    yaw_to_rot)


def test_quaternion_90deg_about_z_is_wxyz():
    q = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # (w, x, y, z)
    R = quat_to_rot(q)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R, yaw_to_rot(np.pi / 2))


def test_rot_quat_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q2 = rot_to_quat(quat_to_rot(q))
        assert np.allclose(q2, q) or np.allclose(q2, -q)


def test_inverse_and_composition_order():
    T_a_b = make_transform(yaw_to_rot(0.3), [1, 2, 3])
    T_b_c = make_transform(quat_to_rot([0.9, 0.1, -0.2, 0.3]), [-4, 0.5, 2])
    p_c = np.array([[0.5, -1.0, 2.0]])
    via_steps = transform_points(T_a_b, transform_points(T_b_c, p_c))
    assert np.allclose(transform_points(T_a_b @ T_b_c, p_c), via_steps)
    assert np.allclose(invert_transform(T_a_b) @ T_a_b, np.eye(4))
    assert np.allclose(invert_transform(T_a_b), np.linalg.inv(T_a_b))


def test_projection_known_answer_depth_and_bounds():
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    pts = np.array([[0, 0, 10.0], [1, -0.5, 10.0], [0, 0, -5.0], [100, 0, 10.0]])  # camera frame
    uv, depth, valid = project_points(K, np.eye(4), pts, (1600, 900))
    assert np.allclose(uv[0], [800, 450])
    assert np.allclose(uv[1], [900, 400])
    assert depth[2] == -5.0 and not valid[2]  # behind the camera
    assert not valid[3]  # projects far outside the image
    assert valid[:2].all()


def test_ego_to_camera_axes_convention():
    # Camera looking forward along ego +x: ego (x fwd, y left, z up) -> cam (x right, y down, z fwd)
    R_ego_from_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
    T_cam_from_ego = invert_transform(make_transform(R_ego_from_cam, [0, 0, 0]))
    p_cam = transform_points(T_cam_from_ego, np.array([[10.0, 2.0, 1.0]]))[0]
    assert np.allclose(p_cam, [-2.0, -1.0, 10.0])  # left -> negative x, up -> negative y


def test_points_in_box_and_corners():
    R = yaw_to_rot(np.pi / 2)
    corners = box_corners(np.array([5.0, 0, 1]), np.array([2.0, 4.0, 2.0]), R)  # w=2, l=4 along rotated x (=ego y)
    assert np.allclose(corners[:, 1].max(), 2.0) and np.allclose(corners[:, 0].max(), 6.0)
    pts = np.array([[5, 1.9, 1], [5, 2.1, 1], [5.9, 0, 1], [6.1, 0, 1]])
    assert points_in_box(pts, np.array([5.0, 0, 1]), np.array([2.0, 4.0, 2.0]), R).tolist() == [True, False, True, False]


def test_interpolate_pose_midpoint():
    T0 = make_transform(yaw_to_rot(0.0), [0, 0, 0])
    T1 = make_transform(yaw_to_rot(0.4), [2, 0, 0])
    Tm = interpolate_pose(0.5, 0.0, T0, 1.0, T1)
    assert np.allclose(Tm[:3, 3], [1, 0, 0])
    assert np.allclose(Tm[:3, :3], yaw_to_rot(0.2))


def test_iou_2d_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou_2d(a, b), [[1.0, 50 / 150, 0.0]])
    assert iou_2d(np.zeros((0, 4)), b).shape == (0, 3)


@pytest.mark.parametrize("n", [0, 1])
def test_transform_points_small_inputs(n):
    out = transform_points(np.eye(4), np.ones((n, 4)))
    assert out.shape == (n, 4)
