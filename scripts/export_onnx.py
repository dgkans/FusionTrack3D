"""Export YOLO11n to ONNX with the official Ultralytics exporter and validate the graph.

Usage:  python scripts/export_onnx.py [--weights models/yolo11n.pt] [--imgsz 640] [--opset 17]
Weights source: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt (AGPL-3.0)
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install anything implicitly
os.environ.setdefault("YOLO_OFFLINE", "True")

EXPECTED_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", default="models/yolo11n.onnx")
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    from fusiontrack3d.detection import file_sha256

    sha = file_sha256(args.weights)
    print(f"weights sha256={sha} {'(matches pinned release)' if sha == EXPECTED_SHA256 else '(WARNING: differs from pinned hash)'}")
    exported = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=False,
                                         dynamic=False, nms=False, half=False, device="cpu")
    out = Path(args.out)
    if Path(exported).resolve() != out.resolve():
        shutil.move(exported, out)
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    print("onnx.checker: OK, opset", model.opset_import[0].version)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for t in sess.get_inputs():
        print("input ", t.name, t.shape, t.type)
    for t in sess.get_outputs():
        print("output", t.name, t.shape, t.type)
    print(f"onnx sha256={file_sha256(out)} size={out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
