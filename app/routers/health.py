"""
健康检查：给 Docker HEALTHCHECK 和 Render 的 healthCheckPath 用。

这里绝对不能触发推理：健康检查会被高频调用，
而 0.1 vCPU 上一次 640 推理要好几秒，很容易被判定成 unhealthy。
"""
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """存活探针：进程能响应就返回 200。"""
    return {"status": "ok"}
