import numpy as np

from fusiontrack3d.detection import decode_yolo, letterbox, nms


def test_letterbox_nuscenes_resolution():
    img = np.zeros((900, 1600, 3), np.uint8)
    img[..., 2] = 255  # pure red in BGR
    blob, r, (left, top) = letterbox(img, 640)
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    assert np.isclose(r, 0.4) and left == 0 and top == 140
    # Content region is red in RGB channel 0; padding is gray 114/255
    assert np.isclose(blob[0, 0, 320, 320], 1.0) and np.isclose(blob[0, 2, 320, 320], 0.0)
    assert np.isclose(blob[0, 0, 10, 10], 114 / 255)


def _raw_with(boxes_cxcywh, cls_scores):
    """Build a fake (1, 84, A) YOLO output."""
    A = len(boxes_cxcywh)
    raw = np.zeros((1, 84, A), np.float32)
    for a, (b, (c, s)) in enumerate(zip(boxes_cxcywh, cls_scores)):
        raw[0, :4, a] = b
        raw[0, 4 + c, a] = s
    return raw


def test_decode_rescales_to_original_image():
    # Object at original (800, 450) center, 400x200 px -> letterboxed: center (320, 320), 160x80
    raw = _raw_with([(320, 320, 160, 80)], [(2, 0.9)])
    boxes, scores, cls = decode_yolo(raw, 0.4, (0, 140), (1600, 900), 0.25, 0.45, [0, 2])
    assert np.allclose(boxes[0], [600, 350, 1000, 550])
    assert cls.tolist() == [2] and np.isclose(scores[0], 0.9)


def test_decode_filters_classes_threshold_and_nms():
    raw = _raw_with([(320, 320, 160, 80), (322, 320, 160, 80), (100, 300, 40, 90), (500, 300, 50, 50), (320, 320, 160, 80)],
                    [(2, 0.9), (2, 0.8), (0, 0.7), (16, 0.95), (7, 0.6)])
    boxes, scores, cls = decode_yolo(raw, 0.4, (0, 140), (1600, 900), 0.25, 0.45, [0, 2, 7])
    # duplicate car suppressed, dog (16) dropped, truck overlapping car kept (class-aware NMS)
    assert sorted(cls.tolist()) == [0, 2, 7]
    assert np.isclose(scores[cls == 2][0], 0.9)


def test_decode_clips_to_image_and_handles_empty():
    raw = _raw_with([(5, 145, 40, 40)], [(2, 0.9)])
    boxes, _, _ = decode_yolo(raw, 0.4, (0, 140), (1600, 900), 0.25, 0.45, [2])
    assert boxes[0, 0] == 0 and boxes[0, 1] == 0
    boxes, scores, cls = decode_yolo(raw, 0.4, (0, 140), (1600, 900), 0.95, 0.45, [2])
    assert boxes.shape == (0, 4) and len(scores) == 0


def test_nms_keeps_highest():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.5, 0.9, 0.3]), 0.5)
    assert keep.tolist() == [1, 2]
