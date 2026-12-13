# Interview notes

## 60-second pitch
Offline camera-LiDAR perception on nuScenes mini: YOLO11n 2D detection (ONNX Runtime, parity-checked
against PyTorch), LiDAR lifted into each box through an ego-motion-compensated calibration chain,
occlusion-aware robust depth estimation with explicit failure states, world-frame Kalman/Hungarian
tracking, and a separate evaluator that compares against a naive fusion baseline and a camera-only tracker.

## Module walkthrough and likely follow-ups
**Calibration chain.** `T_cam←ego(t_lidar) = inv(T_ego←cam)·inv(T_world←ego(t_cam))·T_world←ego(t_lidar)`.
*Q: why go through the world frame?* Camera and LiDAR keyframes are captured at different times; at
10 m/s a 30 ms offset is 0.3 m. *Q: what about rolling shutter / scan deskew?* Not modelled: the sweep is
treated as instantaneous; I say so in the docs. *Q: quaternion convention?* nuScenes is (w,x,y,z); tested
with a 90° yaw known answer.

**Detector.** Fixed 640×640 letterbox (scale 0.4, 140 px pad for 1600×900), BGR→RGB, /255; decode
`[cx,cy,w,h,80 scores]`, best class per anchor, class-aware NMS by coordinate offset, undo pad/scale,
clip. *Q: why not `model.predict`?* It uses rectangular inference, which a static ONNX graph cannot
reproduce, so parity would compare different inputs. *Q: CoreML speed-up real?* The session reports
providers and 314/320 nodes on CoreML; measured p50 7.6 ms vs 17.2 ms CPU on M5 (synthetic frames).

**Fusion.** Shrunk frustum → occlusion order (box bottom edge) → nearest substantial depth cluster →
MAD → median → class-prior center offset → covariance (spread + floor + 2 % range).
*Debugging story (real, from the synthetic fixture):* far-car estimates were ~10–14 m off. Cause: the
occluding car's points inside the far box were the nearest substantial cluster. A first fix (assign
shared points by depth agreement) failed because the far box's preliminary depth was already wrong —
circular. Ordering by the 2D bottom edge breaks the circularity; synthetic BEV MAE went 2.44 → 1.46 m.
*Q: limitations?* Bottom-edge ordering fails on hills or truncated boxes; the center prior ignores yaw.

**Tracking.** 6-state CV KF, white-noise acceleration Q, variable dt, Joseph-form update. Gating:
class group, 5 m Euclidean, Mahalanobis χ² 13.8. Hungarian via SciPy with an INVALID cost.
*Q: why world frame?* Ego motion is removed, so velocity is absolute and coasting predictions are
physically meaningful. *Q: why Joseph form?* Keeps P symmetric positive semi-definite under rounding.
*Q: how do you avoid reporting predictions as detections?* Track states carry `source=measured|predicted`;
predicted tracks have no box and are excluded from evaluation by default.

**Evaluation.** GT only in `evaluation.py`; eligibility (range, visibility, LiDAR points) with an ignore
set; projected-3D-box 2D GT (an over-approximation, which I call out); AP@0.5 all-point; CLEAR-MOT with
continuity rule and IDF1 via one-to-one ID assignment, both unit-tested on hand examples.
*Q: why not official nuScenes metrics?* They need 3D boxes for 7 classes over all cameras; I only estimate positions.

**Engineering.** Streaming loader, run folders with config/manifest/model hash/providers/timings,
deterministic seeds (`zlib.crc32`, because Python's `hash()` of strings is randomized per process — a bug
I hit), CI without data/models, macOS hidden-`.pth` pitfall documented.

## Real-data debugging story
`inspect-data` crashed on scene-0757 with "truth value of an array is ambiguous": two ego poses shared a
timestamp, so Python's tuple sort fell through to comparing 4x4 numpy matrices. Fixed by sorting on time only.
Calibration was then verified visually: projected LiDAR depth colors match road, poles, pedestrians and facades.

## Numbers to quote (held-out scene-0103 + scene-0916, 81 keyframes, custom subset metrics)
- Fusion BEV MAE 1.32 m (median 0.74 m, coverage 89 %) vs naive 2.66 m; 1° yaw miscalibration → 2.39 m.
- MOTA 0.31 / IDF1 0.49 / 13 IDSW (fused) vs 0.10 / 0.30 / 73 (camera-only), 2D space.
- Detection mean AP@0.5 0.555 (car 0.65, truck 0.70, pedestrian 0.31) vs projected-3D-box GT.
- Latency p50: detector 17.6 ms ONNX CPU, 8.0 ms CoreML, 9.5 ms MPS; end-to-end 26.3 ms on CPU.
- Honest negatives: velocity MAE 0.72 m/s is worse than zero-velocity 0.61 m/s (parked cars); CoreML fails strict parity (min IoU 0.925).
