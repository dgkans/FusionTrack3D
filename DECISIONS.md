# Decisions

| # | Decision | Why | Alternatives considered |
|---|---|---|---|
| D1 | **nuScenes v1.0-mini** (CAM_FRONT + LIDAR_TOP keyframes) as the single real-data adapter | No KITTI data on disk; KITTI tracking is ~50 GB. Mini is ~4 GB, has ego poses per sensor message, calibration, 3D boxes with instance IDs and an official split. | KITTI tracking (too large, no global ego poses in the tracking devkit) |
| D2 | Selective extraction (`scripts/prepare_data.py`) of tables + CAM_FRONT + LIDAR_TOP only | User asked to keep disk usage small; sweeps, 5 other cameras, radar and maps are unused | Extract the whole archive (~4 GB) |
| D3 | Official `mini_train` = dev (tuning), `mini_val` = held-out (scene-0103, scene-0916) | Split by complete scenes, fixed before any tuning | Random frame split (leaks neighbouring frames) |
| D4 | Read nuScenes JSON tables directly, no devkit | Devkit pulls many deps (shapely, descartes, ...). The transform chain is covered by a hand-built table test with known answers. | nuscenes-devkit cross-check (left as optional follow-up) |
| D5 | **YOLO11n** (Ultralytics, AGPL-3.0) as the 2D detector; repo licensed **AGPL-3.0** | Small (2.6 M params), strong COCO baseline, official ONNX exporter. Using Ultralytics code/weights makes AGPL the consistent choice. | Permissive detectors (e.g. via torchvision) — weaker/heavier on CPU |
| D6 | Fixed 640×640 letterbox + own decode/NMS shared by all backends | Guarantees identical pre/post-processing, so parity measures only the forward pass | Ultralytics `predict` (uses rectangular inference → not comparable to a static ONNX graph) |
| D7 | PyTorch/Ultralytics are an **optional extra** (`ultralytics --no-deps`) | Core pipeline needs only ONNX Runtime (~0.3 GB venv); torch adds ~0.7 GB and is needed only for export/parity/native timing | torch as a hard dependency |
| D8 | No Open3D: NumPy/SciPy point-cloud ops (ROI, voxel, RANSAC) | Python 3.13 wheel uncertainty and ~400 MB size; the needed ops are short and testable | Open3D |
| D9 | Late (geometric) fusion: 2D box → frustum points → occlusion-ordered foreground depth cluster → MAD → median | Explainable, no training, honest about what it estimates (visible surface + class-size prior) | Learned BEV fusion (out of scope) |
| D10 | Occlusion ordering by 2D box bottom edge (lower = nearer) | Found on the synthetic fixture: a far car's box absorbed an occluding car's points (14 m errors). Ordering by LiDAR depth was circular. | Depth-agreement voting (first attempt, failed) |
| D11 | Track in the **world frame** using LiDAR-time ego poses; 6-state constant-velocity KF; Mahalanobis + Euclidean + class-group gating; Hungarian (SciPy) | Removes ego motion so velocities are absolute, not sensor-relative | Ego-frame tracking |
| D12 | Camera→LiDAR association composed through the world frame (`cam ← ego(t_cam) ← world ← ego(t_lidar)`) | Camera and LiDAR keyframes are not simultaneous; this compensates ego motion between them | Assume simultaneous capture |
| D13 | Custom CLEAR-MOT / IDF1 evaluator (unit-tested on hand examples); metrics labelled "custom subset" | TrackEval/nuScenes devkit add dependencies; nuScenes official tracking needs 3D boxes + all 7 classes | TrackEval |
| D14 | GT 2D boxes = rectangle around projected 3D box corners | nuScenes has no 2D labels; documented over-approximation lowers IoU for some objects | nuImages (different dataset) |
| D15 | Project folders `.venv`, `data`, `models`, `artifacts` are symlinks to `*.nosync` dirs | Project lives on an iCloud-synced Desktop; `.nosync` stops multi-GB uploads | Move project off Desktop |
