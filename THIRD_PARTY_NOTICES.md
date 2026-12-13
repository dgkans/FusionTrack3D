# Third-party notices

## Model
- **YOLO11n** by Ultralytics — weights `yolo11n.pt` from
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
  (sha256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`). Licensed **AGPL-3.0**
  (https://www.ultralytics.com/license). Trained on COCO. Weights and the exported ONNX file are not
  redistributed in this repository; `scripts/export_onnx.py` regenerates the ONNX file locally.
- Ultralytics library (AGPL-3.0) is used for weight loading, native inference and the official ONNX exporter.

## Dataset
- **nuScenes v1.0-mini** © Motional — https://www.nuscenes.org/. Licensed CC BY-NC-SA 4.0 with the
  nuScenes Terms of Use (non-commercial). Not redistributed here: no raw data, annotations or rendered
  nuScenes frames are committed. Users must download it with their own account.
  Citation: H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.
- The official mini split scene lists are copied from nuscenes-devkit (`nuscenes/utils/splits.py`, Apache-2.0).

## Python packages (installed, not vendored)
NumPy (BSD-3), SciPy (BSD-3), OpenCV (Apache-2.0), ONNX Runtime (MIT), ONNX (Apache-2.0),
PyYAML (MIT), Matplotlib (PSF-based), pytest (MIT); optional PyTorch/torchvision (BSD-3).
