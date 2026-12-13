# Measured results

**SYNTHETIC fixture - not real-dataset performance** — sequences syn-100, syn-101, 40 keyframes, detector backend `synthetic-mock`.

## Detection (CAM_FRONT, projected-3D-box GT, IoU 0.5)

| class | GT | detections | AP@0.5 | precision@op | recall@op |
|---|---|---|---|---|---|
| car | 96 | 96 | 0.861 | 0.865 | 0.865 |
| truck | 30 | 29 | 0.967 | 1.000 | 0.967 |
| bus | 0 | 0 | n/a | 0.000 | 0.000 |
| pedestrian | 48 | 46 | 0.958 | 1.000 | 0.958 |
| **mean** | | | **0.929** | | |

## Camera-LiDAR fusion (detections matched to GT; error vs GT 3D box center, ego frame)

| estimate | coverage | n | BEV MAE [m] | BEV median [m] | BEV RMSE [m] | >2 m | MAE on common subset [m] |
|---|---|---|---|---|---|---|---|
| robust_center | 1.000 | 158 | 1.456 | 1.252 | 2.547 | 0.190 | 1.456 |
| robust_surface | 1.000 | 158 | 2.166 | 2.249 | 3.111 | 0.671 | 2.166 |
| naive_center | 1.000 | 158 | 1.914 | 2.249 | 2.413 | 0.639 | 1.914 |

## Tracking (custom CLEAR-MOT/IDF1 implementation)

| tracker | space | MOTA | IDF1 | IDSW | FP | FN | Frag | MT/ML (of GT tracks) |
|---|---|---|---|---|---|---|---|---|
| camera-only IoU | 2D IoU>=0.5 | 0.707 | 0.826 | 1 | 0 | 50 | 11 | 8/1 of 12 |
| fused Kalman 3D | 2D IoU>=0.5 | 0.799 | 0.886 | 3 | 0 | 32 | 14 | 7/0 of 12 |
| fused Kalman 3D | BEV <= 2.0 m | 0.552 | 0.753 | 0 | 23 | 55 | 13 | 6/1 of 12 |

Velocity (world frame, tracks with >= 3 updates): MAE 0.270 m/s over 103 matches; zero-velocity baseline 3.676 m/s.

![fusion error](fusion_error_by_range.png)

## Robustness (seeded software perturbations, same frames)

| scenario | params | det. mAP@0.5 | 3D coverage | BEV MAE [m] | BEV MOTA | BEV IDF1 | IDSW |
|---|---|---|---|---|---|---|---|
| clean | {} | 0.929 | 1.000 | 1.456 | 0.552 | 0.753 | 0 |
| point_dropout | {"point_dropout": 0.5} | 0.929 | 1.000 | 1.462 | 0.540 | 0.747 | 0 |
| point_noise | {"point_noise_std_m": 0.1} | 0.929 | 1.000 | 1.357 | 0.592 | 0.776 | 0 |
| lidar_missing | {"lidar_missing_prob": 0.3} | 0.929 | 0.766 | 1.492 | 0.374 | 0.585 | 1 |
| detection_drop | {"detection_drop_prob": 0.3} | 0.666 | 1.000 | 1.676 | 0.402 | 0.575 | 2 |
| calib_rotation | {"calib_yaw_deg": 1.0} | 0.614 | 1.000 | 1.738 | 0.569 | 0.762 | 0 |
| calib_translation | {"calib_translation_m": 0.1} | 0.916 | 1.000 | 1.399 | 0.557 | 0.757 | 0 |
| timestamp_offset | {"timestamp_offset_s": 0.05} | 0.908 | 1.000 | 1.415 | 0.552 | 0.753 | 0 |

![robustness](robustness.png)

## Latency (preloaded frames, disk I/O and model load excluded)

Apple M5, 16.0 GB, macOS-26.6-arm64-arm-64bit-Mach-O, Python 3.13.5; 10 frames x 3 repeats, input [800, 450] -> 640x640.

| backend | providers | preprocess p50 | inference p50 / p95 | postprocess p50 | detector FPS (p50) |
|---|---|---|---|---|---|
| onnx-cpu | CPUExecutionProvider | 1.427 ms | 15.109 / 16.34 ms | 0.589 ms | 58.27 |
| onnx-coreml | CoreMLExecutionProvider, CPUExecutionProvider | 1.583 ms | 5.347 / 5.458 ms | 0.623 ms | 132.33 |
| torch-cpu | torch:cpu | 1.325 ms | 37.947 / 38.346 ms | 0.54 ms | 25.1 |
| torch-mps | torch:mps | 1.371 ms | 6.146 / 6.55 ms | 0.534 ms | 124.94 |

Other stages (with `onnx-cpu`): point-cloud filter p50 4.408 ms, fusion p50 0.1 ms, tracking p50 0.012 ms; end-to-end p50 21.92 ms / p95 25.208 ms (45.62 FPS). Peak RSS 793.3 MB.

### Native vs ONNX parity

| reference | candidate | raw max abs diff | match rate | min IoU | max score diff | pass |
|---|---|---|---|---|---|---|
| onnx-cpu | onnx-coreml | 34.314026 | 0.0 | None | None | n/a |
| onnx-cpu | torch-cpu | 0.012451 | 0.0 | None | None | n/a |
| onnx-cpu | torch-mps | 0.012665 | 0.0 | None | None | n/a |

Tolerance: pass if match_rate >= 0.98, min IoU >= 0.95 and max score diff <= 0.02.

![latency](latency.png)
