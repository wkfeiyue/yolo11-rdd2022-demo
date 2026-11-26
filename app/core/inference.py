"""
推理核心：只依赖 onnxruntime / numpy / PIL。

这个模块可以被 FastAPI、CLI 脚本、单元测试分别 import，
不需要启动 Web 服务就能验证推理逻辑。
"""
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

# 类别顺序必须和训练时一致，否则框的对、标签全错
CLASSES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole",
}

# 模型默认输入边长。如果 ONNX 里是静态输入，以模型里的为准（见 _static_input_size）
DEFAULT_INPUT_SIZE = 640


def _static_input_size(shape) -> int | None:
    """静态输入时返回边长；动态维度返回 None，交给 DEFAULT_INPUT_SIZE。"""
    try:
        h, w = shape[2], shape[3]
    except (IndexError, TypeError):
        return None
    if isinstance(h, int) and isinstance(w, int) and 0 < h == w:
        return h
    return None


def _num_classes_from_shape(shape) -> int | None:
    """
    从输出形状推类别数，别把 8 写死：换模型 / 换 imgsz 时能立刻报错，
    而不是静默按错误的类别数切分通道。

    YOLO 导出的两种布局都兼容：(1, 4+nc, anchors) 和 (1, anchors, 4+nc)。
    """
    dims = [d for d in shape if isinstance(d, int) and d > 0]
    if len(dims) < 2:
        return None
    channels = min(dims[-2:])   # 通道数一定小于 anchors 数
    return channels - 4


class InferenceEngine:
    """
    封装 ONNX Session 和推理前后处理。

    用类而不是模块级函数，好处是：
    1. session 和 input_name 是实例状态，不需要 global
    2. 测试时可以 new 一个 Engine 指向小模型，不动生产代码
    3. 未来需要多模型（比如按国家分支）时，new 多个 Engine 即可
    """

    def __init__(self, model_path: str, num_threads: int | None = None):
        so = ort.SessionOptions()
        # 线上跑的是 0.1~0.5 vCPU 的小实例，线程开多了只有切换开销。
        # 本地想跑满核就用环境变量 ORT_NUM_THREADS 覆盖。
        if num_threads is None:
            num_threads = int(os.getenv("ORT_NUM_THREADS", "1"))
        so.intra_op_num_threads = max(1, num_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # 关掉 CPU 内存池：小实例只有 512MB，池化的峰值比省下的分配更危险
        so.enable_cpu_mem_arena = False

        self.session = ort.InferenceSession(
            model_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_size = _static_input_size(inp.shape) or DEFAULT_INPUT_SIZE

        # 启动时就把「模型类别数」和「代码里的 CLASSES」对齐好，
        # 对不上直接抛错，别等到线上把坑洞标成长裂缝
        num_classes = _num_classes_from_shape(self.session.get_outputs()[0].shape)
        if num_classes is not None and num_classes != len(CLASSES):
            raise ValueError(
                f"模型输出 {num_classes} 类，但 CLASSES 里定义了 {len(CLASSES)} 类"
                f"（{list(CLASSES.values())}），请先对齐再启动"
            )

        # warmup：把冷启动开销挪到初始化阶段
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        for _ in range(3):
            self.session.run(None, {self.input_name: dummy})

    @staticmethod
    def _letterbox(img: Image.Image, size: int = DEFAULT_INPUT_SIZE):
        """等比缩放 + 灰边填充，返回 blob 和坐标还原参数。"""
        w, h = img.size
        ratio = min(size / w, size / h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        img_resized = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas.paste(img_resized, (pad_x, pad_y))
        blob = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return blob, ratio, pad_x, pad_y

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45):
        """纯 numpy 的 NMS，避免引入 torchvision / cv2。只处理单一类别。"""
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = (
                (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
                + (boxes[order[1:], 2] - boxes[order[1:], 0])
                * (boxes[order[1:], 3] - boxes[order[1:], 1])
                - inter
            )
            iou = inter / (union + 1e-9)
            order = order[1:][iou <= iou_thr]
        return keep

    def _nms_per_class(self, boxes, scores, cls_ids, iou_thr: float = 0.45):
        """
        按类别分别做 NMS。

        如果所有类别一起做，一个坑洞框会把它里面的细裂缝框压掉——
        这两类本来就常常重叠，所以必须分开。
        """
        keep = []
        for c in np.unique(cls_ids):
            idx = np.flatnonzero(cls_ids == c)
            keep.extend(idx[self._nms(boxes[idx], scores[idx], iou_thr)])
        # 全局按置信度降序，前端直接按顺序画就行
        return sorted(keep, key=lambda i: -scores[i])

    def infer(self, img: Image.Image, conf_thr: float = 0.25) -> list[dict]:
        """
        单图推理，返回 [{"class_id", "class_name", "confidence", "bbox"}, ...]。
        bbox 是原图像素坐标 [x1, y1, x2, y2]。
        """
        orig_w, orig_h = img.size
        blob, ratio, pad_x, pad_y = self._letterbox(img, self.input_size)
        output = self.session.run(None, {self.input_name: blob})[0]

        pred = output[0]
        if pred.shape[0] > pred.shape[1]:
            # 少数导出工具给的是 (anchors, 4+nc)，转成通道在前
            pred = pred.T

        cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
        cls_scores = pred[4:]
        cls_ids = cls_scores.argmax(axis=0)
        confs = cls_scores.max(axis=0)

        mask = confs >= conf_thr
        if not mask.any():
            return []
        cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
        cls_ids, confs = cls_ids[mask], confs[mask]

        x1 = (cx - w / 2 - pad_x) / ratio
        y1 = (cy - h / 2 - pad_y) / ratio
        x2 = (cx + w / 2 - pad_x) / ratio
        y2 = (cy + h / 2 - pad_y) / ratio
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

        keep = self._nms_per_class(boxes, confs, cls_ids)
        return [
            {
                "class_id": int(cls_ids[i]),
                "class_name": CLASSES[int(cls_ids[i])],
                "confidence": round(float(confs[i]), 4),
                "bbox": [round(float(v), 1) for v in boxes[i]],
            }
            for i in keep
        ]
