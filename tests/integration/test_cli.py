"""End-to-end CLI tests. Synthetic ones always run; real-data ones skip without licensed files."""

import json
from pathlib import Path

import pytest

from fusiontrack3d.cli import main

ROOT = Path(__file__).resolve().parents[2]
NUSCENES = ROOT / "data/nuscenes/v1.0-mini/sample.json"
ONNX = ROOT / "models/yolo11n.onnx"


def _run_dir(capsys) -> Path:
    out = capsys.readouterr().out
    return Path(next(line.split("=", 1)[1] for line in out.splitlines() if line.startswith("RUN_DIR=")))


def test_synthetic_run_and_evaluate(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert main(["run", "--config", "configs/synthetic.yaml", "--max-frames", "8", "--output-dir", str(tmp_path),
                 "--evaluate"]) == 0
    rd = _run_dir(capsys)
    for name in ("config.yaml", "manifest.json", "run_info.json", "tracks3d.jsonl", "tracks3d.csv", "timing.csv",
                 "metrics.json", "demo.mp4"):
        assert (rd / name).exists(), name
    m = json.loads((rd / "metrics.json").read_text())
    assert m["is_synthetic"] and "SYNTHETIC" in m["label"] and m["num_frames"] == 16
    assert m["fusion"]["robust_center"]["coverage"] > 0.8
    assert m["tracking_bev"]["fused_kalman_3d"]["num_gt"] > 0
    info = json.loads((rd / "run_info.json").read_text())
    assert info["is_synthetic"] and info["detector"]["backend"] == "synthetic-mock"


def test_synthetic_run_is_deterministic(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    outs = []
    for i in range(2):
        main(["run", "--config", "configs/synthetic.yaml", "--max-frames", "5", "--no-video", "--output-dir", str(tmp_path / str(i))])
        outs.append((_run_dir(capsys) / "tracks3d.jsonl").read_text())
    assert outs[0] == outs[1]


def test_robustness_cli_synthetic(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert main(["robustness", "--config", "configs/synthetic.yaml", "--max-frames", "6", "--output-dir", str(tmp_path),
                 "--scenarios", "clean,lidar_missing"]) == 0
    rows = json.loads(next(tmp_path.glob("*/robustness.json")).read_text())
    clean, missing = rows
    assert missing["fusion_coverage"] < clean["fusion_coverage"]


def test_cli_rejects_mock_detector_on_real_dataset(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert main(["run", "--config", "configs/default.yaml", "--backend", "synthetic-mock"]) == 2
    assert "only be used with the synthetic" in capsys.readouterr().err


@pytest.mark.skipif(not (NUSCENES.exists() and ONNX.exists()), reason="nuScenes v1.0-mini (licensed) or ONNX model not present")
def test_real_nuscenes_short_run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert main(["run", "--config", "configs/default.yaml", "--sequences", "scene-0103", "--max-frames", "3",
                 "--no-video", "--output-dir", str(tmp_path), "--evaluate"]) == 0
    m = json.loads((_run_dir(capsys) / "metrics.json").read_text())
    assert not m["is_synthetic"] and m["num_frames"] == 3
    assert m["detection"]["per_class"]["car"]["num_det"] > 0


@pytest.mark.skipif(not (ONNX.exists() and (ROOT / "models/yolo11n.pt").exists()), reason="model files not present")
def test_native_vs_onnx_parity_on_sample_image():
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    import cv2
    import numpy as np

    from fusiontrack3d.benchmark import parity
    from fusiontrack3d.config import DEFAULTS
    from fusiontrack3d.detection import YoloDetector
    from fusiontrack3d.types import Frame

    import ultralytics

    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets/bus.jpg"))
    h, w = img.shape[:2]
    frame = Frame("s", 0, "f", 0, 0, "", "", img, None, np.eye(3), np.eye(4), np.eye(4), (w, h))
    p = parity(YoloDetector(DEFAULTS["detector"], "onnx-cpu"), YoloDetector(DEFAULTS["detector"], "torch-cpu"), [frame])
    assert p["match_rate"] >= 0.98 and p["min_iou_matched"] >= 0.95 and p["max_score_abs_diff"] <= 0.02
