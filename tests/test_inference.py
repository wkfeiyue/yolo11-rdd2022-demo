"""推理核心的单元测试：不启动 Web 服务，直接验证 letterbox / NMS / infer 契约。"""
import numpy as np
import pytest
from PIL import Image

from app.core.inference import (
    CLASSES,
    InferenceEngine,
    _num_classes_from_shape,
    _static_input_size,
)


@pytest.fixture(scope="module")
def engine(model_path):
    return InferenceEngine(str(model_path), num_threads=1)


def test_letterbox_keeps_aspect_ratio():
    # 1280x640 的图缩到 640：比例 0.5，上下各补 160 像素灰边
    blob, ratio, pad_x, pad_y = InferenceEngine._letterbox(
        Image.new("RGB", (1280, 640), 0), 640
    )
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert blob.max() <= 1.0
    assert ratio == pytest.approx(0.5)
    assert (pad_x, pad_y) == (0, 160)


def test_nms_suppresses_overlapping_boxes():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = InferenceEngine._nms(boxes, scores, iou_thr=0.45)
    # 前两个 IoU 很高，只留置信度更高的那个；第三个独立保留
    assert keep == [0, 2]


def test_nms_per_class_keeps_different_classes():
    # 同一个位置上两类框重叠：类无关的 NMS 会压掉一个，按类 NMS 应该都留下
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    cls_ids = np.array([0, 2])
    engine = InferenceEngine.__new__(InferenceEngine)   # 不需要真的加载模型
    keep = engine._nms_per_class(boxes, scores, cls_ids)
    assert sorted(keep) == [0, 1]


def test_static_input_size_detects_dynamic():
    assert _static_input_size([1, 3, 640, 640]) == 640
    assert _static_input_size([1, 3, "h", "w"]) is None


def test_num_classes_from_shape_both_layouts():
    assert _num_classes_from_shape([1, 8, 8400]) == 4          # (1, 4+nc, anchors)
    assert _num_classes_from_shape([1, 8400, 8]) == 4          # (1, anchors, 4+nc)
    assert _num_classes_from_shape(["batch", 8, 8400]) == 4    # 只动态 batch
    assert _num_classes_from_shape(["batch", "ch", "a"]) is None  # 全动态时跳过校验


def test_infer_contract_on_random_image(engine):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    # 阈值拉高，随机噪声基本不会产生检出；这里只验证契约和坐标范围
    detections = engine.infer(img, conf_thr=0.9)
    assert isinstance(detections, list)
    for det in detections:
        assert set(det) == {"class_id", "class_name", "confidence", "bbox"}
        assert det["class_id"] in CLASSES
        assert det["class_name"] == CLASSES[det["class_id"]]
        assert 0.0 <= det["confidence"] <= 1.0
        x1, y1, x2, y2 = det["bbox"]
        assert 0 <= x1 <= x2 <= img.width + 1
        assert 0 <= y1 <= y2 <= img.height + 1


def test_infer_high_threshold_returns_empty(engine):
    img = Image.new("RGB", (320, 240), (114, 114, 114))
    assert engine.infer(img, conf_thr=1.0) == []
