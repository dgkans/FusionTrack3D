import numpy as np
import pytest

from fusiontrack3d.config import ConfigError, load_config
from fusiontrack3d.evaluation import MotFrame, average_precision, clear_mot, match_detections


def test_average_precision_hand_example():
    # ranked: TP, FP, TP with 3 GT -> recall steps 1/3 (p=1), 2/3 (p=2/3); AP = 1/3*1 + 1/3*2/3
    ap, _, _ = average_precision(np.array([0.9, 0.8, 0.7]), np.array([True, False, True]), 3)
    assert np.isclose(ap, 1 / 3 + 2 / 9)
    assert np.isnan(average_precision(np.array([]), np.array([], bool), 0)[0])
    assert average_precision(np.array([0.5]), np.array([False]), 2)[0] == 0


def test_match_detections_class_aware_with_ignore():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    ign = np.array([[50, 50, 60, 60]], float)
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 0, 30, 10], [50, 50, 60, 61]], float)
    match, ignored = match_detections(boxes, ["car", "car", "truck", "car"], np.array([0.9, 0.8, 0.7, 0.6]), gt,
                                      ["car", "car"], ign, 0.5)
    assert match.tolist() == [0, -1, -1, -1]  # duplicate is FP; truck vs car GT is not a match
    assert ignored.tolist() == [False, False, False, True]


def _f(gt, pred, valid_pairs):
    sim = np.full((len(gt), len(pred)), -np.inf)
    for g, p in valid_pairs:
        sim[g, p] = 1.0
    return MotFrame(gt, pred, sim)


def test_clear_mot_id_switch_fragmentation_and_idf1():
    frames = [
        _f(["A"], [1], [(0, 0)]),
        _f(["A"], [1], [(0, 0)]),
        _f(["A"], [], []),  # missed -> FN, later fragmentation
        _f(["A"], [2], [(0, 0)]),  # different ID -> IDSW
        _f(["A"], [2, 3], [(0, 0)]),  # extra prediction -> FP
    ]
    m = clear_mot(frames)
    assert (m["tp"], m["fn"], m["fp"], m["idsw"], m["frag"]) == (4, 1, 1, 1, 1)
    assert np.isclose(m["mota"], 1 - 3 / 5)
    # best one-to-one: A<->1 (2 frames) or A<->2 (2 frames): IDTP = 2 -> IDF1 = 4 / (5 + 5)
    assert np.isclose(m["idf1"], 0.4)


def test_clear_mot_prefers_continuity():
    # Both preds valid for A in frame 2; keeping the previous ID avoids a spurious switch
    m = clear_mot([_f(["A"], [1, 2], [(0, 0)]), _f(["A"], [2, 1], [(0, 0), (0, 1)])])
    assert m["idsw"] == 0


def test_config_validation(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("detector:\n  backendd: onnx-cpu\n")
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(p)
    p.write_text("detector:\n  backend: synthetic-mock\n")
    with pytest.raises(ConfigError, match="only be used with the synthetic"):
        load_config(p)
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    cfg = load_config("configs/synthetic.yaml", {"dataset": {"max_frames": 3}})
    assert cfg["dataset"]["max_frames"] == 3 and cfg["detector"]["backend"] == "synthetic-mock"
