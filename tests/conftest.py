"""共享 fixture。整个测试会话只加载一次模型（warmup 在小实例上并不便宜）。"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def model_path() -> Path:
    path = ROOT / "best_sim.onnx"
    assert path.exists(), f"缺少模型文件 {path}（是不是没 git lfs pull / 没提交？）"
    return path


@pytest.fixture(scope="session")
def client():
    # with 会触发 lifespan，引擎在这里初始化并 warmup；结束时会正常关闭
    with TestClient(app) as c:
        yield c
