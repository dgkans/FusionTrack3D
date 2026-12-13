# FusionTrack3D — camera-LiDAR fusion and 3D multi-object tracking (offline)

FusionTrack3D takes the front camera and the roof LiDAR from a real self-driving dataset and works out
where every car and pedestrian is in 3D. Then it follows each one over time.

The camera tells you what an object is. The LiDAR tells you how far away it is. This project joins the two.
A YOLO11n detector finds objects in the image. LiDAR points that land inside each box give the distance.
A Kalman filter keeps track of each object from frame to frame and gives it a steady ID and a speed.
At the end the evaluator checks everything against the dataset's ground truth.

I built this as a portfolio project to learn sensor fusion properly. It is not a self-driving system.
It makes no safety claims and has never run on a real car. It also has no learned 3D detector.
Everything runs offline on a laptop CPU.

![Synthetic demo: camera view with tracked boxes on the left and bird's-eye view on the right](docs/media/demo_synthetic.gif)

*The clip above uses the synthetic test scene because nuScenes images can't be redistributed here.
Run the commands below to make the same video on real nuScenes data.*

> **Status:** v1 is done. I tested it on an Apple M5 MacBook Air with Python 3.13.
> All 47 tests pass and the full held-out evaluation on real nuScenes scenes runs end to end.
> CI runs on Ubuntu and macOS with Python 3.12 and 3.13 and it passes.
> All measured numbers are in [results/nuscenes/RESULTS.md](results/nuscenes/RESULTS.md).

## Architecture
```mermaid
flowchart LR
  CAM[CAM_FRONT] --> DET[YOLO11n<br/>ONNX Runtime CPU · CoreML · torch]
  LID[LIDAR_TOP] --> PC[ego frame · ROI · RANSAC ground]
  POSE[ego poses + calibration] --> CAL[cam ← ego(t_cam) ← world ← ego(t_lidar)]
  DET --> FUS[occlusion-ordered frustum association<br/>foreground depth cluster · MAD · median]
  PC --> FUS
  CAL --> FUS
  FUS --> KF[world-frame CV Kalman + Hungarian]
  DET --> IOU[camera-only IoU tracker baseline]
  KF --> VIS[overlay + BEV MP4 · JSONL/CSV tracks]
  KF --> EV[evaluator]
  IOU --> EV
  GT[(annotations)] -. evaluator only .-> EV
```
Details: [architecture](docs/architecture.md) · [algorithms](docs/algorithms.md) · [evaluation protocol](docs/evaluation.md).

## Key ideas
- **Late (geometric) fusion vs learned fusion.** A 2D detector says *what* and *where in the image*; LiDAR
  points that project into the box say *how far*. Nothing is trained, every step is inspectable, and
  failure states (`no_lidar`, `too_few_points`, `ambiguous_depth`) are explicit. A learned BEV fusion network
  would regress full 3D boxes (size, yaw) but needs GPUs, training data and is harder to debug.
- **Transforms.** `T_a_from_b` maps b→a and composes right-to-left. Camera and LiDAR keyframes are tens of ms
  apart, so points go `LiDAR → ego(t_lidar) → world → ego(t_cam) → camera`; the offset is measured per frame.
- **Why robust filtering.** A box contains road, background and occluders as well as the object. The robust
  estimator processes boxes near-to-far (bottom edge), lets nearer objects claim their points, picks the
  nearest substantial depth cluster, rejects MAD outliers, then takes the median. It is compared with a naive
  "median of all points in the box" baseline on the same detections.
- **Tracking.** Measurements are moved into the world frame with the ego pose, so the filter's velocity is the
  object's own velocity (ego motion removed). Gating: class group, 5 m, Mahalanobis d² ≤ 13.8. Lifecycle:
  tentative → confirmed (2 hits) → lost/coasting (reported as `predicted`) → deleted after 1.6 s.
- **Accuracy vs latency.** On real frames the detector takes ~17 ms of the 26 ms end-to-end on CPU, point-cloud
  filtering ~8 ms, and fusion + tracking about 1 ms. CoreML/MPS halve detector time; CoreML's reduced
  precision moves some boxes (min IoU 0.925 vs CPU), so the CPU graph stays the reference.

## Setup (macOS Apple Silicon; Linux works the same)
```bash
uv venv --python 3.13 .venv            # or: python3.13 -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
# optional native extra (PyTorch inference, ONNX export, parity): ~0.7 GB
uv pip install --python .venv/bin/python torch torchvision onnx psutil requests
uv pip install --python .venv/bin/python --no-deps ultralytics==8.4.236 ultralytics-thop
python scripts/setup/check_environment.py
```
If `import fusiontrack3d` fails on macOS, the `.pth` file carries the hidden flag (Python ≥ 3.13 skips it):
`chflags nohidden .venv/lib/python3.13/site-packages/*.pth`, or prefix commands with `PYTHONPATH=src`.
Exact tested versions: [requirements.lock](requirements.lock).

### Model
```bash
mkdir -p models
curl -L -o models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
python scripts/export_onnx.py          # -> models/yolo11n.onnx, runs onnx.checker and prints graph I/O
```

### Data (nuScenes v1.0-mini, manual download)
Get `v1.0-mini.tgz` from https://www.nuscenes.org/nuscenes#download with your own account, put it in `data/`, then:
```bash
python scripts/prepare_data.py --tgz data/v1.0-mini.tgz --out data/nuscenes   # keeps ~0.5 GB; delete the .tgz afterwards
```

## Commands
```bash
python -m pytest -q
python -m fusiontrack3d doctor
python -m fusiontrack3d run --config configs/synthetic.yaml --evaluate             # no downloads needed
python -m fusiontrack3d inspect-data --config configs/default.yaml --split all --overlay artifacts/overlays
python -m fusiontrack3d run --config configs/default.yaml --split dev --max-frames 20 --evaluate   # tuning/sanity on dev only
python -m fusiontrack3d run --config configs/default.yaml --backend onnx-cpu --evaluate           # held-out: scene-0103, scene-0916
python -m fusiontrack3d evaluate --run-dir artifacts/runs/<run-folder>
python -m fusiontrack3d benchmark --config configs/default.yaml --frames 20 --repeats 3
python -m fusiontrack3d robustness --config configs/evaluation.yaml
python -m fusiontrack3d report --metrics <run>/metrics.json --robustness <robustness-dir>/robustness.json \
    --benchmark <bench-dir>/benchmark.json --out results/nuscenes
```
Each run writes `artifacts/runs/<timestamp>_<dataset>_<backend>/` with config, manifest, run info (environment,
model hash, providers), detections, fused measurements, tracks (JSONL + CSV), per-frame timing, `demo.mp4`
and calibration overlays. The video's title bar shows processing ms/frame; playback is a fixed 2 FPS replay.

## Results (nuScenes v1.0-mini held-out: scene-0103 + scene-0916, 81 keyframes)
Custom subset metrics on CAM_FRONT keyframes. They are **not** official nuScenes benchmark numbers.
Protocol: [docs/evaluation.md](docs/evaluation.md). Full tables and charts: [results/nuscenes/RESULTS.md](results/nuscenes/RESULTS.md).

| What | Result |
|---|---|
| 2D detection, AP@0.5 vs projected-3D-box GT | car 0.650, truck 0.704, pedestrian 0.311 → mean 0.555 (no buses in held-out scenes) |
| Fusion BEV error to GT box center, robust (proposed) | MAE 1.32 m, median 0.74 m, coverage 88.9 % of matched detections (n=335) |
| Fusion BEV error, naive frustum median (baseline) | MAE 2.66 m, median 1.36 m, coverage 93.9 % (n=354); 2.23 m on the common subset |
| Tracking in 2D (IoU ≥ 0.5): fused 3D Kalman vs camera-only IoU | MOTA 0.307 vs 0.101 · IDF1 0.487 vs 0.303 · ID switches 13 vs 73 |
| Tracking in BEV (≤ 2 m), fused | MOTA 0.383 · IDF1 0.545 · 6 ID switches |
| Velocity (world frame) | MAE 0.72 m/s, **worse** than a zero-velocity guess (0.61 m/s): most held-out objects are parked |
| Native vs ONNX parity (20 real frames) | torch-cpu and torch-mps: 100 % matched, min IoU ≥ 0.99998, identical scores → pass. onnx-coreml: 98.4 % matched, min IoU 0.925 → **fails** the pre-set tolerance; CoreML is optional and not the reference |
| Detector latency p50 (Apple M5, 640×640) | onnx-cpu 17.6 ms · onnx-coreml 8.0 ms · torch-cpu 40.2 ms · torch-mps 9.5 ms |
| End-to-end p50 (onnx-cpu, I/O excluded) | 26.3 ms/frame (38 FPS); point-cloud filtering 8.2 ms, fusion 0.8 ms, tracking 0.2 ms; peak RSS 892 MB |

Robustness (same frames, seeded software perturbations): a 1° camera-yaw miscalibration hurts fusion
most (BEV MAE 1.32 → 2.39 m); 50 % point dropout lowers coverage 0.89 → 0.75; LiDAR missing in 30 % of
frames lowers coverage to 0.65 and BEV MOTA 0.38 → 0.23; dropping 30 % of detections lowers BEV MOTA to
0.21; 0.10 m point noise has no measurable effect.

On the dev split (mini_train, 323 frames; used only for sanity checks, no tuning) the same pattern held:
robust 1.39 m vs naive 2.22 m BEV MAE, fused MOTA 0.23 vs camera-only 0.07.
Synthetic smoke-test numbers live separately in [results/synthetic](results/synthetic/RESULTS.md).

### Failure cases seen
- **Distant/small objects**: 30 % of fused detections end as `too_few_points` (32-beam LiDAR at 2 Hz keyframes).
- **Pedestrians**: lowest AP (0.31), partly because projected-3D-box GT is a loose 2D box for thin objects.
- **Camera-only tracking at 2 Hz**: boxes move too far between keyframes for IoU association (73 ID switches).
- **Velocity on parked cars**: position noise turns into spurious motion; zero velocity is a better guess here.

## What it does NOT do
No 3D box size/yaw estimation (position + uncertainty only, center approximated by a class-size prior);
no LiDAR scan deskewing; no learned 3D detector or BEV fusion; only the front camera; 2 Hz keyframes only;
no official nuScenes benchmark numbers; no real weather/hardware failure testing; no Windows run verified (CI covers Ubuntu and macOS only).

## Demo recording guide
After the real run: open `artifacts/runs/<run>/demo.mp4` (held-out scenes scene-0103 and scene-0916; their
official descriptions are printed by `inspect-data`). Look for persistent IDs, ring markers for coasting
predictions, and gray boxes for detections without a valid 3D estimate. nuScenes visuals are CC BY-NC-SA: share only non-commercially with attribution, or record
the synthetic demo instead (`configs/synthetic.yaml`), which is fully shareable.

## Attribution and license
Code: AGPL-3.0 ([LICENSE](LICENSE)), chosen because the pipeline uses Ultralytics (AGPL-3.0) code and weights.
nuScenes (Motional, CC BY-NC-SA 4.0) and YOLO11n are not redistributed. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
