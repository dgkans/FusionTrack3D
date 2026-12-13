"""Latency benchmark per stage and native-vs-ONNX detector parity on identical in-memory inputs."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from .datasets import build_dataset, selected_sequences
from .detection import YoloDetector, letterbox
from .fusion import Fuser
from .geometry import iou_2d
from .pipeline import environment_info, peak_rss_mb
from .pointcloud import filter_points
from .tracking import KalmanTracker3D

ALL_BACKENDS = ("onnx-cpu", "onnx-coreml", "torch-cpu", "torch-mps")


def _stats(v: list[float]) -> dict:
    a = np.array(v)
    return {"p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "mean_ms": round(float(a.mean()), 3), "n": int(len(a))}


def load_frames(cfg: dict, n: int) -> list:
    ds = build_dataset(cfg)
    frames = []
    for seq in selected_sequences(ds, cfg):
        for f in ds.frames(seq, n - len(frames)):
            frames.append(f)
        if len(frames) >= n:
            break
    return frames


def parity(ref: YoloDetector, other: YoloDetector, frames: list) -> dict:
    """Compare raw outputs and decoded detections of two backends on the same images."""
    raw_diff, matched, total_ref, total_other, ious, score_diff, label_mismatch = [], 0, 0, 0, [], [], 0
    for f in frames:
        blob, _, _ = letterbox(f.image, ref.imgsz)
        a, b = ref.forward(blob), other.forward(blob)
        raw_diff.append(float(np.abs(a - b).max()))
        da, db = ref.detect(f), other.detect(f)
        total_ref, total_other = total_ref + len(da), total_other + len(db)
        if not da or not db:
            continue
        iou = iou_2d(np.array([d.box for d in da]), np.array([d.box for d in db]))
        used = set()
        for i in np.argsort(-np.array([d.score for d in da])):
            j = int(np.argmax(iou[i]))
            if iou[i, j] >= 0.9 and j not in used:
                used.add(j)
                matched += 1
                ious.append(float(iou[i, j]))
                score_diff.append(abs(da[i].score - db[j].score))
                label_mismatch += da[i].label != db[j].label
    return {"reference": ref.backend, "candidate": other.backend, "frames": len(frames),
            "raw_output_max_abs_diff": round(max(raw_diff), 6) if raw_diff else None,
            "detections_reference": total_ref, "detections_candidate": total_other, "matched_iou_ge_0.9": matched,
            "match_rate": round(matched / max(total_ref, total_other, 1), 4),
            "mean_iou_matched": round(float(np.mean(ious)), 5) if ious else None,
            "min_iou_matched": round(float(np.min(ious)), 5) if ious else None,
            "max_score_abs_diff": round(float(np.max(score_diff)), 5) if score_diff else None,
            "label_mismatches": int(label_mismatch),
            "tolerance": "pass if match_rate >= 0.98, min IoU >= 0.95 and max score diff <= 0.02"}


def run_benchmark(cfg: dict, backends: list[str], num_frames: int, repeats: int, warmup: int, out_dir: Path,
                  log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames(cfg, num_frames)  # preloaded: disk I/O excluded from all timings
    if not frames or any(f.image is None for f in frames):
        raise RuntimeError("Benchmark needs frames with camera images")
    log(f"[bench] {len(frames)} frames preloaded from {cfg['dataset']['name']} ({frames[0].sequence_id}), "
        f"warmup={warmup}, repeats={repeats}")
    results = {"environment": environment_info(), "num_frames": len(frames), "repeats": repeats, "warmup": warmup,
               "dataset": cfg["dataset"]["name"], "is_synthetic": frames[0].is_synthetic,
               "image_size": frames[0].image_size, "imgsz": cfg["detector"]["imgsz"],
               "threads": cfg["detector"]["threads"] or "runtime default",
               "note": "disk I/O and one-time model load excluded; timings use time.perf_counter; MPS synchronized",
               "backends": {}, "parity": [], "non_detector_stages": {}}
    detectors = {}
    for b in backends:
        try:
            dcfg = copy.deepcopy(cfg["detector"])
            t0 = time.perf_counter()
            det = YoloDetector(dcfg, b)
            load_ms = (time.perf_counter() - t0) * 1e3
        except Exception as exc:  # optional backends may be unavailable
            log(f"[bench] backend {b} unavailable: {exc}")
            results["backends"][b] = {"available": False, "error": str(exc)}
            continue
        detectors[b] = det
        for f in frames[:1] * warmup:
            det.detect(f)
        stages = {"preprocess": [], "inference": [], "postprocess": [], "detector_total": []}
        for _ in range(repeats):
            for f in frames:
                det.detect(f)
                for k in ("preprocess", "inference", "postprocess"):
                    stages[k].append(det.timings[k])
                stages["detector_total"].append(sum(det.timings.values()))
        res = {"available": True, "providers": det.providers, "model_load_ms": round(load_ms, 1),
               **{k: _stats(v) for k, v in stages.items()}}
        res["detector_fps_p50"] = round(1000 / res["detector_total"]["p50_ms"], 2)
        results["backends"][b] = res
        log(f"[bench] {b:12s} providers={det.providers} detector p50={res['detector_total']['p50_ms']:.1f} ms "
            f"p95={res['detector_total']['p95_ms']:.1f} ms")

    # Non-detector stages measured once on the reference detections
    ref_b = "onnx-cpu" if "onnx-cpu" in detectors else next(iter(detectors), None)
    if ref_b:
        ref = detectors[ref_b]
        fuser, trk = Fuser(cfg["fusion"]), KalmanTracker3D(cfg["tracking"])
        st = {"pointcloud": [], "fusion": [], "tracking": [], "end_to_end": []}
        for r in range(repeats):
            trk.reset()
            for f in frames:
                t0 = time.perf_counter()
                d2 = ref.detect(f)
                t1 = time.perf_counter()
                filt = filter_points(f.points_ego, cfg["pointcloud"], cfg["seed"])
                t2 = time.perf_counter()
                fused = fuser.fuse(f, d2, filt.points)
                t3 = time.perf_counter()
                trk.step(f"{f.sequence_id}_r{r}", f.frame_id, f.timestamp, fused, f.T_world_from_ego)
                t4 = time.perf_counter()
                st["pointcloud"].append((t2 - t1) * 1e3)
                st["fusion"].append((t3 - t2) * 1e3)
                st["tracking"].append((t4 - t3) * 1e3)
                st["end_to_end"].append((t4 - t0) * 1e3)
        results["non_detector_stages"] = {"detector_backend": ref_b, **{k: _stats(v) for k, v in st.items()}}
        e2e = results["non_detector_stages"]["end_to_end"]["p50_ms"]
        results["non_detector_stages"]["end_to_end_fps_p50"] = round(1000 / e2e, 2)
        log(f"[bench] end-to-end ({ref_b}) p50={e2e:.1f} ms  pointcloud p50={results['non_detector_stages']['pointcloud']['p50_ms']:.1f} "
            f"fusion p50={results['non_detector_stages']['fusion']['p50_ms']:.1f} tracking p50={results['non_detector_stages']['tracking']['p50_ms']:.2f}")
        for b, det in detectors.items():
            if b != ref_b:
                p = parity(ref, det, frames)
                if p["detections_reference"] == 0 and p["detections_candidate"] == 0:
                    ok = None  # nothing detected by either backend: parity not evaluable on these frames
                else:
                    ok = bool(p["match_rate"] >= 0.98 and (p["min_iou_matched"] or 0) >= 0.95
                              and (p["max_score_abs_diff"] or 0) <= 0.02)
                p["pass"] = ok
                results["parity"].append(p)
                log(f"[parity] {ref_b} vs {b}: match_rate={p['match_rate']} min IoU={p['min_iou_matched']} "
                    f"max score diff={p['max_score_abs_diff']} raw max diff={p['raw_output_max_abs_diff']} -> "
                    f"{'NOT EVALUABLE (no detections)' if ok is None else ('PASS' if ok else 'FAIL')}")
    results["peak_rss_mb"] = round(peak_rss_mb(), 1)
    (out_dir / "benchmark.json").write_text(json.dumps(results, indent=1))
    return results
