# Progress log

## 2026-12-12
- Machine: macOS 26.6 (arm64), Apple M5, 16 GB RAM, 10 cores, ~283 GB free. Python 3.13.5 (Homebrew), uv 0.13.1.
- `uv venv --python /opt/homebrew/bin/python3.13 .venv`; core deps installed; torch 2.15.0 + torchvision 0.29.2 + ultralytics 8.4.236 (`--no-deps`) as optional extra. venv ≈ 1.0 GB.
- ONNX Runtime 1.32.0 providers: CoreMLExecutionProvider, CPUExecutionProvider. torch MPS available.
- Downloaded `yolo11n.pt` (official release, sha256 0ebbc80d…). `python scripts/export_onnx.py` → `models/yolo11n.onnx` (opset 17, onnx.checker OK, input images[1,3,640,640], output output0[1,84,8400]).
- Parity on Ultralytics `bus.jpg`: onnx-cpu, torch-cpu, torch-mps identical detections; onnx-coreml within 0.01 score / <1 px.
- Bug found on synthetic data: far object's box absorbed occluder points (BEV errors ~14 m). Fixed with occlusion ordering by box bottom edge (D10). Synthetic robust BEV MAE 2.44 → 1.46 m.
- macOS pitfall: uv-installed files carry the UF_HIDDEN flag → Python 3.13 ignores the editable `.pth`. Fix `chflags nohidden …/*.pth`; `pythonpath=src` added for pytest.
- Project folders with large content moved to `*.nosync` (iCloud Desktop).
- Tests: `python -m pytest -q` → 46 passed, 1 skipped (real-data test; nuScenes absent).
- Synthetic smoke run, robustness (8 scenarios) and benchmark commands run OK.

## Blocker
- nuScenes v1.0-mini must be downloaded by the user (account + terms). Then:
  `python scripts/prepare_data.py --tgz data/v1.0-mini.tgz --out data/nuscenes`

## Next
1. inspect-data + calibration overlays on real frames (verify alignment visually).
2. Dev-split sanity run (`--split dev`), then frozen held-out run + evaluate.
3. Benchmark + parity on real frames, robustness on held-out, report → `results/`.
4. Finish README with measured numbers.

## 2026-12-12 (later)
- Clean-install check in a fresh core-only venv (318 MB, no torch/models): 45 passed, 2 skipped; synthetic run + evaluate OK.
- The macOS hidden flag is re-applied to the whole venv tree by something outside the project; use `PYTHONPATH=src` as a fallback (documented).
- Synthetic report generated: `results/synthetic/` (clearly labelled, ~80 KB).
- README, interview notes, resume-bullet draft written; real metrics left empty on purpose.
- Still blocked on nuScenes v1.0-mini download (user action).

## 2026-12-12 (real data)
- User downloaded v1.0-mini.tgz (4,168,148,189 bytes) to data/. `prepare_data.py` streamed it without error: kept 822 files (370 MB), 404 CAM_FRONT + 404 LIDAR_TOP keyframes.
- inspect-data: 10 scenes, 404 keyframes, 0 excluded; camera-LiDAR offset 35–40 ms. Bug fixed: pose sort compared numpy arrays on equal timestamps.
- Overlays (scene-0103, scene-0916) verified visually.
- Dev run (mini_train, 323 frames): sanity only, no tuning.
- Held-out run (configs/evaluation.yaml, 81 frames) + evaluate; robustness (8 scenarios); benchmark (20 frames × 3) with parity.
- Results in results/nuscenes/ (RESULTS.md, charts, metrics JSON). 47 tests pass.
- Demo video: artifacts/runs/*_heldout_video/demo.mp4 (local only, not committed: nuScenes imagery).

## 2026-12-13
- Pushed to https://github.com/dgkans/FusionTrack3D. GitHub Actions run 49050951961: 4/4 jobs green (ubuntu/macos × py3.12/3.13).
- Demo video writer switched to H.264 (avc1); mp4v output did not play in QuickTime/VS Code.
