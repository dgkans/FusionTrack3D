# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: fusiontrack3d` right after `pip install -e .` on macOS | Files copied from some package caches carry the `UF_HIDDEN` flag; Python ≥ 3.13 skips hidden `.pth` files. `chflags nohidden .venv/lib/python3.*/site-packages/*.pth`. `python scripts/setup/check_environment.py` detects this. |
| `nuScenes tables not found` | Run `python scripts/prepare_data.py --tgz data/v1.0-mini.tgz --out data/nuscenes` after downloading the archive yourself. |
| `ONNX model not found` | `python scripts/export_onnx.py` (needs the optional native extra). |
| `torch backends need the optional native extra` | Install torch/torchvision/onnx and `pip install --no-deps ultralytics ultralytics-thop`. |
| CoreML warning "number of partitions supported by CoreML: 5" | Expected: ONNX Runtime runs 314/320 nodes on CoreML, the rest on CPU. Providers are printed per run. |
| `demo.mp4` shows a green/blank screen | It was encoded as MPEG-4 Part 2 (`mp4v`), which QuickTime/VS Code cannot decode. The writer now uses H.264 (`avc1`) first and prints the codec used; re-run to regenerate. |
| No `demo.mp4` | No usable encoder → frames are written as JPEGs in `demo/` instead. |
| Project on iCloud Desktop uploads GBs | Keep `.venv`, `data`, `models`, `artifacts` as symlinks to `*.nosync` directories (iCloud skips them). |
| Ultralytics tries to download/install things | The CLI sets `YOLO_OFFLINE=True` and `YOLO_AUTOINSTALL=False`. |
