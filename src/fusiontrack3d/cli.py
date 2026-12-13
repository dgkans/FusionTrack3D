"""Command line interface: python -m fusiontrack3d <command> ..."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from .config import ConfigError, load_config  # noqa: E402


def _overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    if getattr(args, "backend", None):
        o.setdefault("detector", {})["backend"] = args.backend
    if getattr(args, "max_frames", None):
        o.setdefault("dataset", {})["max_frames"] = args.max_frames
    if getattr(args, "sequences", None):
        o.setdefault("dataset", {})["sequences"] = args.sequences.split(",")
    if getattr(args, "split", None):
        o.setdefault("dataset", {})["split"] = args.split
    if getattr(args, "dataset_root", None):
        o.setdefault("dataset", {})["root"] = args.dataset_root
    if getattr(args, "output_dir", None):
        o.setdefault("output", {})["dir"] = args.output_dir
    if getattr(args, "seed", None) is not None:
        o["seed"] = args.seed
    if getattr(args, "no_video", False):
        o.setdefault("output", {})["video"] = False
    return o


def cmd_doctor(args) -> int:
    from .pipeline import environment_info

    info = environment_info()
    print(json.dumps(info, indent=1))
    ok = True
    try:
        import onnxruntime as ort

        print("onnxruntime providers:", ort.get_available_providers())
    except ImportError:
        print("ERROR: onnxruntime missing")
        ok = False
    try:
        import torch

        print(f"torch {torch.__version__}: mps available={torch.backends.mps.is_available()}")
    except ImportError:
        print("torch not installed (optional: only needed for torch-* backends and ONNX export)")
    import numpy as np

    from .pointcloud import fit_ground_ransac

    pts = np.c_[np.random.default_rng(0).uniform(-10, 10, (500, 2)), np.zeros(500)]
    plane, mask = fit_ground_ransac(pts, 0.1, 50, 10)
    print(f"point-cloud check: RANSAC ground plane normal={np.round(plane[:3], 3)} inliers={mask.sum()}/500")
    for p in ("models/yolo11n.onnx", "models/yolo11n.pt", "data/nuscenes/v1.0-mini/sample.json"):
        print(f"{'found  ' if Path(p).exists() else 'missing'} {p}")
    import shutil

    print(f"free disk: {shutil.disk_usage('.').free / 2**30:.1f} GB")
    return 0 if ok else 1


def cmd_inspect(args) -> int:
    from .datasets import build_dataset, selected_sequences

    cfg = load_config(args.config, _overrides(args))
    ds = build_dataset(cfg)
    man = ds.manifest()
    print(f"dataset={man['dataset']} synthetic={man['is_synthetic']} split_source={man.get('split_source', 'fixture')}")
    for s in man["sequences"]:
        off = s.get("camera_lidar_offset_s") or {}
        print(f"  {s['sequence_id']:11s} split={s['split']:8s} frames={s.get('num_keyframes', s.get('num_frames'))} "
              f"usable={s.get('num_usable', '-')} span={s['time_span_s']}s offset(max|mean)={off.get('max_abs', '-')}|"
              f"{off.get('mean_abs', '-')} classes={s.get('annotation_class_counts', '-')}")
    print(f"  excluded frames: {len(man['excluded_frames'])}")
    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(man, indent=1))
        print(f"manifest written to {out}")
    # Validate the first frame of each selected sequence: shapes, dtypes, finite values, projection overlap
    import numpy as np

    from .geometry import project_points

    for seq in selected_sequences(ds, cfg):
        f = next(ds.frames(seq, 1))
        pts = f.points_ego
        _, _, valid = project_points(f.K, f.T_cam_from_ego, pts, f.image_size) if pts is not None else (None, None, np.zeros(0, bool))
        print(f"  [{seq}] image={None if f.image is None else f.image.shape} lidar={None if pts is None else pts.shape} "
              f"dtype={None if pts is None else pts.dtype} finite={None if pts is None else bool(np.isfinite(pts).all())} "
              f"in_image={int(valid.sum())} cam-lidar dt={f.sensor_offset_s * 1e3:+.1f} ms flags={f.flags}")
        if args.overlay and f.image is not None and pts is not None:
            import cv2

            from .visualization import calibration_overlay

            p = Path(args.overlay) / f"calibration_{seq}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), calibration_overlay(f, pts))
            print(f"    overlay -> {p}")
    return 0


def cmd_run(args) -> int:
    from .pipeline import run_pipeline

    cfg = load_config(args.config, _overrides(args))
    run_dir = run_pipeline(cfg, tag=args.tag or "")
    if args.evaluate:
        from .evaluation import evaluate_run

        evaluate_run(run_dir)
    print(f"RUN_DIR={run_dir}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import evaluate_run

    ev = load_config(args.config)["evaluation"] if args.config else None
    evaluate_run(args.run_dir, ev)
    return 0


def cmd_benchmark(args) -> int:
    from .benchmark import ALL_BACKENDS, run_benchmark

    cfg = load_config(args.config, _overrides(args))
    if cfg["dataset"]["name"] == "synthetic":
        cfg["detector"]["backend"] = "onnx-cpu"  # benchmark times the real detector on rendered frames
    backends = args.backends.split(",") if args.backends else list(ALL_BACKENDS)
    out = Path(args.out or f"artifacts/benchmarks/{time.strftime('%Y%m%d-%H%M%S')}_{cfg['dataset']['name']}")
    run_benchmark(cfg, backends, args.frames, args.repeats, args.warmup, out)
    print(f"BENCH_DIR={out}")
    return 0


def cmd_robustness(args) -> int:
    from .evaluation import evaluate_run
    from .pipeline import make_run_dir, run_pipeline
    from .robustness import SCENARIOS, Perturbation

    cfg = load_config(args.config, _overrides(args))
    scenarios = args.scenarios.split(",") if args.scenarios else list(SCENARIOS)
    root = make_run_dir(cfg, "robustness")
    rows = []
    for sc in scenarios:
        pert = None if sc == "clean" else Perturbation(sc, cfg["robustness"], seed=cfg["seed"])
        rd = run_pipeline(cfg, run_dir=root / sc, perturbation=pert, render=False)
        m = evaluate_run(rd, log=lambda *_: None)
        f = m["fusion"].get(f"{cfg['fusion']['method']}_center", {})
        t = m["tracking_bev"]["fused_kalman_3d"]
        rows.append({"scenario": sc, "params": json.dumps({k: v for k, v in (pert.describe() if pert else {}).items()
                                                           if k not in ("scenario", "seed")}),
                     "mean_ap50": m["detection"]["mean_ap50"], "fusion_coverage": f.get("coverage"),
                     "bev_mae": f.get("bev_error_m", {}).get("mae"), "mota_bev": t["mota"], "idf1_bev": t["idf1"],
                     "idsw_bev": t["idsw"], "mota_2d": m["tracking_2d"]["fused_kalman_3d"]["mota"]})
        print(f"[robustness] {sc:18s} coverage={rows[-1]['fusion_coverage']} BEV MAE={rows[-1]['bev_mae']} "
              f"MOTA_bev={t['mota']:.3f} IDF1_bev={t['idf1']:.3f} IDSW={t['idsw']}")
    (root / "robustness.json").write_text(json.dumps(rows, indent=1))
    print(f"ROBUSTNESS_DIR={root}")
    return 0


def cmd_report(args) -> int:
    from .report import write_results

    metrics = json.loads(Path(args.metrics).read_text()) if args.metrics else None
    rob = json.loads(Path(args.robustness).read_text()) if args.robustness else None
    bench = json.loads(Path(args.benchmark).read_text()) if args.benchmark else None
    print(f"written {write_results(Path(args.out), metrics, rob, bench)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fusiontrack3d", description="Offline camera-LiDAR fusion and 3D tracking")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, config_default="configs/default.yaml"):
        sp.add_argument("--config", default=config_default)
        sp.add_argument("--backend", choices=["onnx-cpu", "onnx-coreml", "torch-cpu", "torch-mps", "synthetic-mock"])
        sp.add_argument("--max-frames", type=int)
        sp.add_argument("--sequences", help="comma-separated sequence/scene IDs (overrides split)")
        sp.add_argument("--split", choices=["dev", "heldout", "all"])
        sp.add_argument("--dataset-root")
        sp.add_argument("--output-dir")
        sp.add_argument("--seed", type=int)

    sub.add_parser("doctor", help="check environment, providers, models and data").set_defaults(fn=cmd_doctor)
    sp = sub.add_parser("inspect-data", help="manifest, sensor offsets, per-sequence sanity checks")
    common(sp)
    sp.add_argument("--out", help="write manifest JSON here")
    sp.add_argument("--overlay", help="directory for LiDAR-on-image calibration overlays")
    sp.set_defaults(fn=cmd_inspect)
    sp = sub.add_parser("run", help="run the pipeline and write a run folder")
    common(sp)
    sp.add_argument("--no-video", action="store_true")
    sp.add_argument("--evaluate", action="store_true", help="evaluate right after the run")
    sp.add_argument("--tag")
    sp.set_defaults(fn=cmd_run)
    sp = sub.add_parser("evaluate", help="evaluate a run folder against ground truth")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--config", help="optional config whose evaluation section overrides the run's")
    sp.set_defaults(fn=cmd_evaluate)
    sp = sub.add_parser("benchmark", help="per-stage latency and native-vs-ONNX parity")
    common(sp)
    sp.add_argument("--backends", help=f"comma list (default: all available)")
    sp.add_argument("--frames", type=int, default=20)
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--warmup", type=int, default=5)
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_benchmark)
    sp = sub.add_parser("robustness", help="seeded degradation experiments + evaluation")
    common(sp, "configs/evaluation.yaml")
    sp.add_argument("--scenarios", help="comma list (default: all)")
    sp.set_defaults(fn=cmd_robustness)
    sp = sub.add_parser("report", help="charts + RESULTS.md from metrics/robustness/benchmark JSON")
    sp.add_argument("--metrics")
    sp.add_argument("--robustness")
    sp.add_argument("--benchmark")
    sp.add_argument("--out", default="results")
    sp.set_defaults(fn=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
