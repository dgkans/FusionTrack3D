"""End-to-end offline run: detect -> filter LiDAR -> fuse -> track -> render/export, per run folder."""

from __future__ import annotations

import csv
import json
import platform
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .config import dump_config
from .datasets import build_dataset, selected_sequences
from .detection import build_detector
from .fusion import Fuser
from .pointcloud import filter_points
from .robustness import Perturbation
from .tracking import IouTracker2D, KalmanTracker3D
from .types import FusedMeasurement
from .visualization import Renderer, VideoSink, calibration_overlay


def environment_info() -> dict:
    import importlib.metadata as md

    pkgs = {}
    for name in ("numpy", "scipy", "opencv-python-headless", "onnxruntime", "onnx", "pyyaml", "matplotlib", "torch",
                 "torchvision", "ultralytics"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "packages": pkgs}
    try:
        import subprocess

        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        info["memory_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30, 1)
    except Exception:  # non-macOS
        pass
    return info


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024  # bytes on macOS, KiB on Linux


def _fused_dict(m: FusedMeasurement) -> dict:
    lst = lambda a: None if a is None else [round(float(v), 4) for v in a]  # noqa: E731
    return {"box": lst(m.detection.box), "label": m.detection.label, "score": round(m.detection.score, 4),
            "status": m.status, "num_points": m.num_points, "position_ego": lst(m.position_ego),
            "surface_ego": lst(m.surface_ego), "depth": None if m.depth is None else round(m.depth, 3)}


def make_run_dir(cfg: dict, tag: str = "") -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{cfg['dataset']['name']}_{cfg['detector']['backend']}{'_' + tag if tag else ''}"
    run_dir = Path(cfg["output"]["dir"]) / name
    i = 1
    while run_dir.exists():
        run_dir = Path(f"{run_dir}_{i}")
        i += 1
    run_dir.mkdir(parents=True)
    return run_dir


def run_pipeline(cfg: dict, run_dir: Path | None = None, perturbation: Perturbation | None = None,
                 render: bool | None = None, tag: str = "", log=print) -> Path:
    """Run the full pipeline over the configured sequences and write a self-describing run folder."""
    dataset = build_dataset(cfg)
    sequences = selected_sequences(dataset, cfg)
    detector = build_detector(cfg, dataset)
    fuser = Fuser(cfg["fusion"])
    tracker3d, tracker2d = KalmanTracker3D(cfg["tracking"]), IouTracker2D(cfg["tracking"])
    render = cfg["output"]["video"] if render is None else render
    run_dir = run_dir or make_run_dir(cfg, tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(dump_config(cfg))
    (run_dir / "manifest.json").write_text(json.dumps(dataset.manifest(), indent=1))
    if perturbation:
        perturbation.configure_dataset(dataset)
    info = {"command": " ".join(sys.argv), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": dataset.name,
            "is_synthetic": dataset.is_synthetic, "sequences": sequences, "detector": detector.describe(),
            "perturbation": perturbation.describe() if perturbation else None, "environment": environment_info(),
            "timing_note": "processing = detection + pointcloud + fusion + tracking; excludes disk I/O (load) and rendering"}
    log(f"[run] {run_dir}  dataset={dataset.name} synthetic={dataset.is_synthetic} sequences={sequences} "
        f"backend={detector.backend} providers={getattr(detector, 'providers', [])}")

    files = {k: open(run_dir / f"{k}.jsonl", "w") for k in ("detections", "fused", "tracks3d", "tracks2d")}
    timing_rows = []
    renderer = Renderer() if render else None
    sink = VideoSink(run_dir / "demo.mp4", cfg["output"]["video_fps"]) if render else None
    n_frames = 0
    status_counts: dict[str, int] = {}
    try:
        for seq in sequences:
            frames = dataset.frames(seq, cfg["dataset"]["max_frames"])
            first = True
            while True:
                t_load = time.perf_counter()
                frame = next(frames, None)
                if frame is None:
                    break
                tm = {"load": (time.perf_counter() - t_load) * 1e3}
                if perturbation:
                    frame = perturbation.apply_frame(frame)
                dets = detector.detect(frame)
                tm.update(detector.timings)
                if perturbation:
                    dets = perturbation.apply_detections(dets)

                t0 = time.perf_counter()
                filt = filter_points(frame.points_ego, cfg["pointcloud"], seed=cfg["seed"])
                t1 = time.perf_counter()
                pts = filt.points if frame.points_ego is not None else None
                fused = fuser.fuse(frame, dets, pts)
                t2 = time.perf_counter()
                naive = fuser.fuse(frame, dets, pts, method="naive" if fuser.cfg["method"] == "robust" else "robust")
                t3 = time.perf_counter()
                tracks3d = tracker3d.step(seq, frame.frame_id, frame.timestamp, fused, frame.T_world_from_ego)
                t4 = time.perf_counter()
                track_dets = [d for d in dets if d.score >= cfg["fusion"]["min_score"]]
                tracks2d = tracker2d.step(seq, frame.frame_id, frame.timestamp, track_dets)
                t5 = time.perf_counter()
                tm.update({"pointcloud": (t1 - t0) * 1e3, "fusion": (t2 - t1) * 1e3, "fusion_alt": (t3 - t2) * 1e3,
                           "tracking3d": (t4 - t3) * 1e3, "tracking2d": (t5 - t4) * 1e3})
                tm["processing"] = sum(tm[k] for k in ("preprocess", "inference", "postprocess", "pointcloud", "fusion", "tracking3d"))
                tm["total"] = tm["processing"]

                base = {"sequence_id": seq, "frame_id": frame.frame_id, "frame_index": frame.frame_index,
                        "timestamp": frame.timestamp, "flags": frame.flags}
                files["detections"].write(json.dumps({**base, "detections": [
                    {"box": [round(float(v), 2) for v in d.box], "label": d.label, "score": round(d.score, 4)} for d in dets]}) + "\n")
                files["fused"].write(json.dumps({**base, "num_points_raw": filt.num_raw, "num_points_roi": filt.num_roi,
                                                 "num_points_ground": filt.num_ground, "num_points_kept": len(filt.points),
                                                 "method": fuser.cfg["method"], "measurements": [_fused_dict(m) for m in fused],
                                                 "alt_measurements": [_fused_dict(m) for m in naive]}) + "\n")
                files["tracks3d"].write(json.dumps({**base, "tracks": [t.to_dict() for t in tracks3d]}) + "\n")
                files["tracks2d"].write(json.dumps({**base, "tracks": [t.to_dict() for t in tracks2d]}) + "\n")
                for m in fused:
                    status_counts[m.status] = status_counts.get(m.status, 0) + 1

                if render:
                    t6 = time.perf_counter()
                    if first and frame.image is not None and pts is not None:
                        cv2.imwrite(str(run_dir / f"calibration_{seq}.jpg"), calibration_overlay(frame, frame.points_ego))
                    sink.write(renderer.render(frame, pts, fused, tracks3d, tm))
                    tm["render"] = (time.perf_counter() - t6) * 1e3
                timing_rows.append({"sequence_id": seq, "frame_index": frame.frame_index, **{k: round(v, 3) for k, v in tm.items()}})
                first = False
                n_frames += 1
    finally:
        for f in files.values():
            f.close()
    video = sink.close() if sink else ""

    if timing_rows:
        keys = list(dict.fromkeys(k for r in timing_rows for k in r))
        with open(run_dir / "timing.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(timing_rows)
    _export_tracks_csv(run_dir)
    proc = np.array([r["processing"] for r in timing_rows]) if timing_rows else np.zeros(1)
    info.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "num_frames": n_frames, "video": video,
                 "fusion_status_counts": status_counts, "peak_rss_mb": round(peak_rss_mb(), 1),
                 "processing_ms_p50": round(float(np.percentile(proc, 50)), 2),
                 "processing_ms_p95": round(float(np.percentile(proc, 95)), 2)})
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=1))
    log(f"[run] done: {n_frames} frames, fusion status {status_counts}, processing p50 {info['processing_ms_p50']} ms "
        f"(first frame includes warm-up), video={video or 'off'}")
    return run_dir


def _export_tracks_csv(run_dir: Path) -> None:
    with open(run_dir / "tracks3d.jsonl") as fin, open(run_dir / "tracks3d.csv", "w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["sequence_id", "frame_id", "timestamp", "track_id", "label", "status", "source", "score",
                    "x_world", "y_world", "z_world", "vx_world", "vy_world", "x_ego", "y_ego", "z_ego", "hits"])
        for line in fin:
            for t in json.loads(line)["tracks"]:
                pw, vw, pe = t["position_world"] or [None] * 3, t["velocity_world"] or [None] * 3, t["position_ego"] or [None] * 3
                w.writerow([t["sequence_id"], t["frame_id"], t["timestamp"], t["track_id"], t["label"], t["status"],
                            t["source"], t["score"], *pw, vw[0], vw[1], *pe, t["hits"]])
