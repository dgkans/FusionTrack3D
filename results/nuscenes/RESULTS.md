# Measured results

**nuScenes v1.0-mini custom subset metrics (not official nuScenes benchmark numbers)** — sequences scene-0103, scene-0916, 81 keyframes, detector backend `onnx-cpu`.

## Detection (CAM_FRONT, projected-3D-box GT, IoU 0.5)

| class | GT | detections | AP@0.5 | precision@op | recall@op |
|---|---|---|---|---|---|
| car | 437 | 884 | 0.650 | 0.627 | 0.684 |
| truck | 25 | 26 | 0.704 | 0.909 | 0.400 |
| bus | 0 | 0 | n/a | 0.000 | 0.000 |
| pedestrian | 203 | 207 | 0.311 | 0.708 | 0.335 |
| **mean** | | | **0.555** | | |

## Camera-LiDAR fusion (detections matched to GT; error vs GT 3D box center, ego frame)

| estimate | coverage | n | BEV MAE [m] | BEV median [m] | BEV RMSE [m] | >2 m | MAE on common subset [m] |
|---|---|---|---|---|---|---|---|
| robust_center | 0.889 | 335 | 1.320 | 0.744 | 2.804 | 0.099 | 1.320 |
| robust_surface | 0.889 | 335 | 1.893 | 1.522 | 3.101 | 0.239 | 1.893 |
| naive_center | 0.939 | 354 | 2.659 | 1.356 | 5.016 | 0.266 | 2.225 |

## Tracking (custom CLEAR-MOT/IDF1 implementation)

| tracker | space | MOTA | IDF1 | IDSW | FP | FN | Frag | MT/ML (of GT tracks) |
|---|---|---|---|---|---|---|---|---|
| camera-only IoU | 2D IoU>=0.5 | 0.101 | 0.303 | 73 | 112 | 413 | 15 | 13/53 of 95 |
| fused Kalman 3D | 2D IoU>=0.5 | 0.307 | 0.487 | 13 | 50 | 398 | 18 | 5/42 of 95 |
| fused Kalman 3D | BEV <= 2.0 m | 0.383 | 0.545 | 6 | 23 | 381 | 10 | 11/36 of 95 |

Velocity (world frame, tracks with >= 3 updates): MAE 0.720 m/s over 229 matches; zero-velocity baseline 0.614 m/s.

![fusion error](fusion_error_by_range.png)

## Robustness (seeded software perturbations, same frames)

| scenario | params | det. mAP@0.5 | 3D coverage | BEV MAE [m] | BEV MOTA | BEV IDF1 | IDSW |
|---|---|---|---|---|---|---|---|
| clean | {} | 0.555 | 0.889 | 1.320 | 0.383 | 0.545 | 6 |
| point_dropout | {"point_dropout": 0.5} | 0.555 | 0.745 | 1.894 | 0.272 | 0.456 | 5 |
| point_noise | {"point_noise_std_m": 0.1} | 0.555 | 0.883 | 1.322 | 0.379 | 0.550 | 4 |
| lidar_missing | {"lidar_missing_prob": 0.3} | 0.555 | 0.650 | 1.363 | 0.230 | 0.375 | 1 |
| detection_drop | {"detection_drop_prob": 0.3} | 0.412 | 0.889 | 1.483 | 0.212 | 0.350 | 11 |
| calib_rotation | {"calib_yaw_deg": 1.0} | 0.555 | 0.881 | 2.388 | 0.301 | 0.486 | 9 |
| calib_translation | {"calib_translation_m": 0.1} | 0.555 | 0.878 | 1.433 | 0.370 | 0.535 | 7 |
| timestamp_offset | {"timestamp_offset_s": 0.05} | 0.555 | 0.878 | 1.438 | 0.364 | 0.526 | 8 |

![robustness](robustness.png)

## Latency (preloaded frames, disk I/O and model load excluded)

Apple M5, 16.0 GB, macOS-26.6-arm64-arm-64bit-Mach-O, Python 3.13.5; 20 frames x 3 repeats, input [1600, 900] -> 640x640.

| backend | providers | preprocess p50 | inference p50 / p95 | postprocess p50 | detector FPS (p50) |
|---|---|---|---|---|---|
| onnx-cpu | CPUExecutionProvider | 1.57 ms | 15.201 / 17.263 ms | 0.827 ms | 56.76 |
| onnx-coreml | CoreMLExecutionProvider, CPUExecutionProvider | 1.616 ms | 5.475 / 5.851 ms | 0.859 ms | 125.44 |
| torch-cpu | torch:cpu | 1.348 ms | 38.103 / 38.333 ms | 0.721 ms | 24.88 |
| torch-mps | torch:mps | 1.426 ms | 7.361 / 9.182 ms | 0.728 ms | 104.99 |

Other stages (with `onnx-cpu`): point-cloud filter p50 8.18 ms, fusion p50 0.805 ms, tracking p50 0.224 ms; end-to-end p50 26.285 ms / p95 29.354 ms (38.04 FPS). Peak RSS 891.7 MB.

### Native vs ONNX parity

| reference | candidate | raw max abs diff | match rate | min IoU | max score diff | pass |
|---|---|---|---|---|---|---|
| onnx-cpu | onnx-coreml | 49.039612 | 0.9843 | 0.92477 | 0.0081 | NO |
| onnx-cpu | torch-cpu | 0.020966 | 1.0 | 0.99999 | 0.0 | yes |
| onnx-cpu | torch-mps | 0.019012 | 1.0 | 0.99998 | 0.0 | yes |

Tolerance: pass if match_rate >= 0.98, min IoU >= 0.95 and max score diff <= 0.02.

![latency](latency.png)
