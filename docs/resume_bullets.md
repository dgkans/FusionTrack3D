# Resume bullets (all numbers from results/nuscenes/RESULTS.md, offline evaluation)

- Built an offline camera-LiDAR perception pipeline in Python on nuScenes v1.0-mini: YOLO11n detection
  exported to ONNX Runtime (parity-verified vs PyTorch CPU/MPS: 100 % detections matched, IoU ≥ 0.9999),
  ego-motion-compensated calibration, and occlusion-aware LiDAR depth association with explicit failure states.
- Reduced 3D position error on held-out scenes from 2.66 m to 1.32 m BEV MAE (median 0.74 m) versus a naive
  frustum-median baseline, and implemented world-frame Kalman/Hungarian multi-object tracking that raised
  MOTA from 0.10 to 0.31 and cut ID switches from 73 to 13 versus a camera-only IoU tracker (custom subset metrics).
- Profiled per-stage latency on Apple M5 (26 ms/frame end-to-end on CPU; detector 17.6 ms ONNX CPU vs 8.0 ms
  CoreML), ran seeded sensor-degradation tests (miscalibration, LiDAR dropout, missed detections), and shipped
  47 pytest tests plus Linux/macOS CI on a no-download synthetic fixture.

Keep the wording "offline evaluation" and "software-only testing"; no deployed-AV or hardware claims.
