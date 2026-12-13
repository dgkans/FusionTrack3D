# Plan

| Milestone | Scope | Status |
|---|---|---|
| M0 Environment & design | venv (Py 3.13 arm64), deps, ONNX providers, config, dataset/model/license decisions | done |
| M1 Data & geometry | nuScenes adapter, synthetic fixture, manifest, transforms, projection, sensor-offset checks, calibration overlay | done (real overlays checked visually) |
| M2 End-to-end perception | YOLO11n detector, LiDAR filtering, occlusion-aware fusion, records, visualization | done (real held-out run) |
| M3 Tracking | CV Kalman 3D (world frame) + Hungarian, lifecycle, camera-only IoU baseline | done + tests |
| M4 Portable model | ONNX export, onnx.checker, parity native vs ONNX (CPU/CoreML/MPS) | done (torch-cpu/mps pass; CoreML fails strict tolerance, optional) |
| M5 Evaluation & experiments | AP@0.5, fusion error/coverage (naive vs robust), CLEAR-MOT/IDF1 2D+BEV, velocity, robustness, latency | done |
| M6 Release | README, docs, CI, license, notices, results, resume/interview notes | done locally (not pushed) |

Evaluation protocol is frozen in `configs/evaluation.yaml` before any real-data result is seen.
Any tuning uses `--split dev` (mini_train) only.
