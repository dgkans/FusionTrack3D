import numpy as np
import pytest

from fusiontrack3d.config import DEFAULTS
from fusiontrack3d.tracking import ConstantVelocityKF, IouTracker2D, KalmanTracker3D
from fusiontrack3d.types import Detection2D, FusedMeasurement

CFG = dict(DEFAULTS["tracking"], min_hits=2, max_age_s=1.0)


def meas(x, y, label="car", score=0.9, box=None):
    d = Detection2D("f", np.array(box if box is not None else [0, 0, 10, 10], float), label, score)
    return FusedMeasurement(d, "ok", 20, position_world=np.array([x, y, 0.8]), covariance=np.eye(3) * 0.09)


def test_kf_predict_uses_dt_and_update_shrinks_covariance():
    kf = ConstantVelocityKF(np.zeros(3), np.eye(3), 5.0, (1.0, 1.0, 0.1))
    kf.x[3:] = [2.0, -1.0, 0.0]
    kf.predict(0.5)
    assert np.allclose(kf.x[:3], [1.0, -0.5, 0.0])
    kf.predict(0.25)
    assert np.allclose(kf.x[:3], [1.5, -0.75, 0.0])
    tr_before = np.trace(kf.P)
    kf.update(np.array([1.5, -0.75, 0.0]), np.eye(3) * 0.1)
    assert np.trace(kf.P) < tr_before
    assert np.allclose(kf.P, kf.P.T) and np.all(np.linalg.eigvalsh(kf.P) > 0)


def test_kf_estimates_velocity_from_noisy_constant_motion():
    rng = np.random.default_rng(0)
    kf = ConstantVelocityKF(np.zeros(3), np.eye(3) * 0.1, 5.0, (0.5, 0.5, 0.1))
    t = 0.0
    for k in range(1, 30):
        dt = 0.5 if k % 3 else 0.3  # variable timestamps
        t += dt
        kf.predict(dt)
        kf.update(np.array([3.0 * t, 1.0 * t, 0.0]) + rng.normal(0, 0.1, 3), np.eye(3) * 0.01)
    assert np.allclose(kf.x[3:5], [3.0, 1.0], atol=0.3)


def test_tracker_crossing_objects_keep_ids():
    trk = KalmanTracker3D(CFG)
    ids = {}
    for k in range(12):
        t = 0.5 * k
        a = meas(10 + 2 * t, -3 + 1.0 * t)  # moving left
        b = meas(10 + 2 * t, 3 - 1.0 * t)  # moving right, paths cross at t=3
        out = trk.step("seq", f"f{k}", t, [a, b] if k % 2 else [b, a])
        confirmed = {s.track_id: s for s in out if s.status == "confirmed"}
        if k >= 1:
            for s in confirmed.values():
                side = np.sign(s.velocity_world[1])
                ids.setdefault(side, set()).add(s.track_id)
    assert len(ids[1.0]) == 1 and len(ids[-1.0]) == 1 and ids[1.0] != ids[-1.0]


def test_lifecycle_tentative_confirmed_lost_recovered_deleted():
    trk = KalmanTracker3D(CFG)
    s = trk.step("seq", "f0", 0.0, [meas(10, 0)])
    assert s[0].status == "tentative"
    s = trk.step("seq", "f1", 0.5, [meas(10, 0)])
    tid = s[0].track_id
    assert s[0].status == "confirmed" and s[0].source == "measured"
    s = trk.step("seq", "f2", 1.0, [])
    assert s[0].status == "lost" and s[0].source == "predicted" and s[0].box is None
    s = trk.step("seq", "f3", 1.5, [meas(10, 0)])
    assert s[0].track_id == tid and s[0].status == "confirmed"  # reacquired with same ID
    trk.step("seq", "f4", 2.0, [])
    trk.step("seq", "f5", 2.5, [])
    assert trk.step("seq", "f6", 3.1, []) == []  # older than max_age_s -> deleted


def test_tentative_track_dies_on_first_miss_and_far_measurement_is_gated():
    trk = KalmanTracker3D(CFG)
    trk.step("seq", "f0", 0.0, [meas(10, 0)])
    assert trk.step("seq", "f1", 0.5, []) == []
    trk.step("seq", "f2", 1.0, [meas(10, 0)])
    out = trk.step("seq", "f3", 1.5, [meas(30, 0)])  # 20 m jump: gated out, tentative track 2 dies, new track 3
    assert [s.track_id for s in out] == [3]


def test_class_gating_and_sequence_reset():
    trk = KalmanTracker3D(CFG)
    trk.step("seq", "f0", 0.0, [meas(10, 0, "car")])
    out = trk.step("seq", "f1", 0.5, [meas(10, 0, "pedestrian")])
    assert len({s.track_id for s in out}) == 1 and out[0].label == "pedestrian"  # car track died, new ped track
    out = trk.step("other", "g0", 100.0, [meas(10, 0)])
    assert len(out) == 1 and out[0].track_id == 1  # IDs and tracks reset per sequence


def test_decreasing_timestamp_raises():
    trk = KalmanTracker3D(CFG)
    trk.step("seq", "f0", 1.0, [])
    with pytest.raises(ValueError):
        trk.step("seq", "f1", 0.5, [])


def test_predicted_tracks_are_not_reported_as_measurements():
    trk = KalmanTracker3D(dict(CFG, min_hits=1))
    trk.step("seq", "f0", 0.0, [meas(10, 0)])
    s = trk.step("seq", "f1", 0.5, [])
    assert s[0].source == "predicted"


def test_iou_tracker_basic():
    trk = IouTracker2D(CFG)
    d = lambda x: Detection2D("f", np.array([x, 0, x + 50, 50.0]), "car", 0.9)  # noqa: E731
    trk.step("s", "f0", 0.0, [d(0)])
    out = trk.step("s", "f1", 0.5, [d(5)])
    assert out[0].status == "confirmed" and out[0].track_id == 1
    out = trk.step("s", "f2", 1.0, [d(200)])  # no overlap -> new track, old one lost
    assert sorted(t.track_id for t in out) == [1, 2]
