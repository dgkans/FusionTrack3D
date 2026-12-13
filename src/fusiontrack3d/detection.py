"""2D object detection: YOLO11n with identical pre/post-processing for every backend.

Backends differ only in how the network forward pass runs:
  onnx-cpu     ONNX Runtime CPUExecutionProvider (portable reference)
  onnx-coreml  ONNX Runtime CoreMLExecutionProvider with CPU fallback (optional)
  torch-cpu    native PyTorch (Ultralytics DetectionModel, fused) on CPU
  torch-mps    native PyTorch on Apple MPS (optional)
The network outputs (1, 4 + 80, A) rows of [cx, cy, w, h, class scores] in letterboxed pixels.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from .types import Detection2D, Frame

COCO_SUBSET = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def letterbox(image_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to ``size``x``size`` with gray (114), as Ultralytics does.

    Returns the NCHW float32 RGB blob in [0, 1], the scale factor and the (left, top) padding.
    """
    h, w = image_bgr.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else image_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # BGR -> RGB, HWC -> NCHW
    return np.ascontiguousarray(blob), r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices sorted by descending score."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=int)


def decode_yolo(
    raw: np.ndarray, scale: float, pad: tuple[float, float], image_size: tuple[int, int],
    conf_threshold: float, iou_threshold: float, class_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw (1, 84, A) output into original-image xyxy boxes, scores and COCO class ids.

    Each anchor takes its best class (single-label), then class-aware NMS is applied.
    Only ``class_ids`` are kept (filtering before class-aware NMS does not change the result).
    """
    pred = raw[0].T  # (A, 84)
    cls_scores = pred[:, 4:]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(cls)), cls]
    keep = (score >= conf_threshold) & np.isin(cls, class_ids)
    pred, cls, score = pred[keep], cls[keep], score[keep]
    if len(pred) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    boxes = (boxes - np.array([pad[0], pad[1], pad[0], pad[1]])) / scale  # undo padding then scaling
    w, h = image_size
    boxes = np.clip(boxes, 0, [w, h, w, h])
    # Class-aware NMS via per-class coordinate offsets (boxes of different classes never overlap)
    offset = cls[:, None].astype(float) * (max(w, h) + 1)
    kept = nms(boxes + offset, score, iou_threshold)
    return boxes[kept], score[kept], cls[kept]


class YoloDetector:
    """YOLO11n wrapper; ``backend`` selects the forward implementation only."""

    def __init__(self, det_cfg: dict, backend: str | None = None) -> None:
        self.cfg = det_cfg
        self.backend = backend or det_cfg["backend"]
        self.imgsz = int(det_cfg["imgsz"])
        self.names = dict(COCO_SUBSET)
        self.class_map: dict[str, str] = det_cfg["class_map"]
        self.class_ids = [i for i, n in self.names.items() if n in self.class_map]
        self.timings: dict[str, float] = {}
        self.providers: list[str] = []
        if self.backend.startswith("onnx"):
            self._init_onnx()
        elif self.backend.startswith("torch"):
            self._init_torch()
        else:
            raise ValueError(f"Unsupported detector backend {self.backend}")

    def _init_onnx(self) -> None:
        import onnxruntime as ort

        path = Path(self.cfg["model_onnx"])
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}. Run `python scripts/export_onnx.py` (needs the native extra).")
        self.model_path, self.model_sha256 = str(path), file_sha256(path)
        opts = ort.SessionOptions()
        if self.cfg.get("threads"):
            opts.intra_op_num_threads = int(self.cfg["threads"])
        providers = ["CPUExecutionProvider"]
        if self.backend == "onnx-coreml":
            if "CoreMLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CoreMLExecutionProvider is not available in this onnxruntime build")
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:  # Ultralytics stores {id: name}; verify our COCO subset matches
            import ast

            names = ast.literal_eval(meta["names"])
            for i, n in COCO_SUBSET.items():
                if names.get(i) != n:
                    raise ValueError(f"Model class {i} is {names.get(i)!r}, expected {n!r}")

    def _init_torch(self) -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("torch backends need the optional native extra (torch + ultralytics)") from exc
        path = Path(self.cfg["model_pt"])
        if not path.is_file():
            raise FileNotFoundError(f"PyTorch weights not found: {path}")
        self.model_path, self.model_sha256 = str(path), file_sha256(path)
        self.torch = torch
        self.device = torch.device("mps" if self.backend == "torch-mps" else "cpu")
        if self.backend == "torch-mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")
        if self.cfg.get("threads"):
            torch.set_num_threads(int(self.cfg["threads"]))
        model = YOLO(str(path)).model
        for i, n in COCO_SUBSET.items():
            if model.names[i] != n:
                raise ValueError(f"Model class {i} is {model.names[i]!r}, expected {n!r}")
        self.model = model.fuse(verbose=False).eval().float().to(self.device)
        self.providers = [f"torch:{self.device.type}"]

    def forward(self, blob: np.ndarray) -> np.ndarray:
        """Raw network output (1, 84, A) as float32 numpy."""
        if self.backend.startswith("onnx"):
            return self.session.run(None, {self.input_name: blob})[0]
        with self.torch.inference_mode():
            out = self.model(self.torch.from_numpy(blob).to(self.device))
            out = out[0] if isinstance(out, (list, tuple)) else out
            if self.device.type == "mps":
                self.torch.mps.synchronize()  # make timing include the asynchronous GPU work
            return out.float().cpu().numpy()

    def detect(self, frame: Frame) -> list[Detection2D]:
        if frame.image is None:
            self.timings = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
            return []
        t0 = time.perf_counter()
        blob, scale, pad = letterbox(frame.image, self.imgsz)
        t1 = time.perf_counter()
        raw = self.forward(blob)
        t2 = time.perf_counter()
        boxes, scores, cls = decode_yolo(raw, scale, pad, frame.image_size, self.cfg["conf_threshold"],
                                         self.cfg["nms_iou"], self.class_ids)
        dets = [Detection2D(frame.frame_id, b, self.class_map[self.names[int(c)]], float(s), int(c))
                for b, s, c in zip(boxes, scores, cls)]
        t3 = time.perf_counter()
        self.timings = {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (t3 - t2) * 1e3}
        return dets

    def describe(self) -> dict:
        return {"model": "yolo11n", "backend": self.backend, "providers": self.providers, "model_path": self.model_path,
                "model_sha256": self.model_sha256, "imgsz": self.imgsz, "conf_threshold": self.cfg["conf_threshold"],
                "nms_iou": self.cfg["nms_iou"], "class_map": self.class_map}


class SyntheticMockDetector:
    """Synthetic-demo-only detector: noisy projections from the simulator (see SyntheticDataset)."""

    backend = "synthetic-mock"

    def __init__(self, dataset) -> None:
        if not getattr(dataset, "is_synthetic", False):
            raise ValueError("SyntheticMockDetector refuses to run on a real dataset")
        self.dataset = dataset
        self.timings: dict[str, float] = {}

    def detect(self, frame: Frame) -> list[Detection2D]:
        t0 = time.perf_counter()
        dets = self.dataset.mock_detections(frame) if frame.image is not None else []
        self.timings = {"preprocess": 0.0, "inference": (time.perf_counter() - t0) * 1e3, "postprocess": 0.0}
        return dets

    def describe(self) -> dict:
        return {"model": "synthetic-mock (not a real detector)", "backend": self.backend, "providers": []}


def build_detector(cfg: dict, dataset) -> YoloDetector | SyntheticMockDetector:
    if cfg["detector"]["backend"] == "synthetic-mock":
        return SyntheticMockDetector(dataset)
    return YoloDetector(cfg["detector"])
