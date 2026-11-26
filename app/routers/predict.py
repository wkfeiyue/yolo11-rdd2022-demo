"""
推理路由：只负责 HTTP 契约（收图、调引擎、返回 JSON）。
不碰 letterbox / NMS / 坐标映射，那些在 core/inference.py 里。
"""
import io
import os
import threading
import time

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas import PredictResponse

router = APIRouter(tags=["inference"])

# 免费实例只有 512MB 内存，一张超大图就能把整个服务打挂，所以在入口就设上限。
# 这两个值都可以用环境变量覆盖（测试里也会用到）。
MAX_UPLOAD_MB = 10
MAX_PIXELS = 24_000_000   # 2400 万像素，解码后约 72MB，留够推理本身的余量

# 关掉 PIL 自带的阈值，改用下面显式的像素检查（顺便避免刷一堆 warning）
Image.MAX_IMAGE_PIXELS = None

# 单实例串行推理：0.1 vCPU 上并发只会互相拖慢，还可能把内存吃光
_infer_lock = threading.Semaphore(1)


def get_engine(request: Request):
    return request.app.state.engine


def _max_upload_bytes() -> int:
    """每次读环境变量，方便测试和部署时用 MAX_UPLOAD_MB 调整。"""
    return int(float(os.getenv("MAX_UPLOAD_MB", MAX_UPLOAD_MB)) * 1024 * 1024)


def _max_pixels() -> int:
    return int(os.getenv("MAX_PIXELS", MAX_PIXELS))


def _load_image(raw: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw))
        # 先只读文件头拿到尺寸，再决定要不要真正解码
        if img.width * img.height > _max_pixels():
            raise HTTPException(
                413, f"图片像素过多（{img.width}x{img.height}），请压缩后再上传"
            )
        # 手机照片带 EXIF 旋转信息，不修正的话框会画歪
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(400, "无法读取图片，请确认上传的是有效图片文件")
    except Exception:
        raise HTTPException(400, "无法读取图片，请确认上传的是有效图片文件")


@router.post("/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0, le=1),
    engine=Depends(get_engine),
):
    """
    用同步 def 而非 async def：ONNX Runtime 的 run 是 CPU 阻塞调用，
    写成 async 会卡住事件循环。FastAPI 看到 def 会自动丢到线程池。
    """
    limit = _max_upload_bytes()
    # 多读 1 字节就能判断是否超限，不用把任意大的请求体全读进内存
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"文件超过 {limit // (1024 * 1024)}MB 上限")
    if not raw:
        raise HTTPException(400, "收到空文件")

    img = _load_image(raw)

    # 拿不到锁说明正在跑另一张图：直接让调用方重试，比排队把线程堆爆更安全
    if not _infer_lock.acquire(blocking=False):
        raise HTTPException(503, "服务正忙，请稍后重试", headers={"Retry-After": "2"})
    try:
        t0 = time.perf_counter()
        detections = engine.infer(img, conf_thr=conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000
    finally:
        _infer_lock.release()

    return PredictResponse(
        # 只回文件名本身，不回完整路径
        filename=os.path.basename(file.filename or "uploaded"),
        detections=detections,
        elapsed_ms=round(elapsed_ms, 1),
    )
