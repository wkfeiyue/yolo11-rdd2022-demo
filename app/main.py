"""
应用入口：创建 app、初始化引擎、挂载路由和静态文件。
业务逻辑都在 routers/ 和 core/ 里，这里只做组装。
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.inference import InferenceEngine
from app.routers import predict, health

# 所有路径都从 __file__ 推出来，不再依赖「从哪个目录启动」。
# 容器里 WORKDIR=/app，本地可能在仓库根目录，两边都能跑。
BASE_DIR = Path(__file__).resolve().parent          # .../app
ROOT_DIR = BASE_DIR.parent                          # 仓库根目录
DEFAULT_MODEL_PATH = ROOT_DIR / "best_sim.onnx"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 引擎挂在 app.state 上，路由通过 Depends 拿到
    # 这样没有全局变量，测试时可以替换成 mock engine
    model_path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    if not model_path.exists():
        raise RuntimeError(
            f"找不到模型文件 {model_path}。请确认 best_sim.onnx 已随仓库一起提交，"
            f"或用环境变量 MODEL_PATH 指定路径。"
        )
    app.state.engine = InferenceEngine(str(model_path))
    yield
    # 关闭时无需清理 ONNX Session，交给 GC


app = FastAPI(
    title="RDD2022 Road Damage Detector",
    version="1.0.0",
    description=(
        "RDD2022 路面病害检测服务：YOLO 导出 ONNX + ONNX Runtime（CPU）。"
        "四类：纵向裂缝 / 横向裂缝 / 龟裂 / 坑洞。"
    ),
    lifespan=lifespan,
)
app.include_router(predict.router)
app.include_router(health.router)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    """根路径返回前端页面。include_in_schema=False 让 /docs 里不显示这个端点。"""
    return FileResponse(BASE_DIR / "static" / "index.html")
