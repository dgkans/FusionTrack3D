# Architecture

```mermaid
flowchart LR
  CAM[CAM_FRONT image] --> DET[YOLO11n detector<br/>onnx-cpu / onnx-coreml / torch-cpu / torch-mps]
  LID[LIDAR_TOP scan] --> TF[lidar→ego calibrated_sensor] --> PC[ROI crop · voxel · RANSAC ground removal]
  POSE[ego poses @ t_lidar, t_cam] --> CAL[T_cam←ego: cam ← ego(t_cam) ← world ← ego(t_lidar)]
  DET --> FUS[Occlusion-ordered frustum association<br/>foreground depth cluster · MAD · median]
  PC --> FUS
  CAL --> FUS
  FUS --> KF[World-frame CV Kalman + gated Hungarian<br/>tentative / confirmed / lost]
  DET --> IOU[Camera-only IoU tracker baseline]
  KF --> OUT[overlay + BEV video · tracks JSONL/CSV]
  KF --> EVAL[Evaluator: AP@0.5 · fusion error/coverage · CLEAR-MOT/IDF1 · velocity]
  IOU --> EVAL
  GT[(nuScenes annotations)] -. evaluator only .-> EVAL
```

| Module | Responsibility |
|---|---|
| `datasets/nuscenes.py` | Reads JSON tables, streams keyframes, composes transforms, flags missing/corrupt inputs, manifest, GT (evaluator only) |
| `datasets/synthetic.py` | Deterministic fixture with the same sensor layout; explicit mock detector |
| `geometry.py` | Quaternions, rigid transforms, projection, 3D boxes, pose interpolation, IoU |
| `detection.py` | Letterbox, backend forward, shared decode + class-aware NMS, class mapping |
| `pointcloud.py` | ROI, voxel downsampling, RANSAC ground plane |
| `fusion.py` | Robust and naive 2D→3D lifting with uncertainty |
| `tracking.py` | Kalman tracker, IoU tracker, lifecycle |
| `pipeline.py` | Orchestration, timing, run folder |
| `evaluation.py` | All metrics; the only GT consumer |
| `robustness.py` / `benchmark.py` / `report.py` | Degradations, latency/parity, charts and RESULTS.md |

## Run folder
`artifacts/runs/<timestamp>_<dataset>_<backend>[_tag]/` contains `config.yaml`, `manifest.json`,
`run_info.json` (command, environment, model hash, providers, status counts, peak RSS),
`detections.jsonl`, `fused.jsonl` (robust + naive per detection), `tracks3d.jsonl/.csv`,
`tracks2d.jsonl`, `timing.csv`, `demo.mp4`, `calibration_<scene>.jpg`, and `metrics.json` after evaluation.
