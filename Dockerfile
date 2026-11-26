# ---------- 阶段 1：builder，只负责装依赖 ----------
# 单独一个阶段的好处：pip 缓存、编译临时产物不会进最终镜像
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- 阶段 2：最终镜像，只含运行所需 ----------
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/best_sim.onnx

# 把 builder 阶段装好的包整体拷过来
COPY --from=builder /install /usr/local

# 模型和业务代码。
# 顺序有讲究：模型基本不变放前面，代码常改放后面，
# 这样改一行代码不会让 10MB 的模型层缓存失效。
COPY best_sim.onnx ./
COPY app/ ./app/

# 容器内以非 root 运行，降低容器逃逸的影响面
RUN useradd -m -u 1000 user && chown -R user /app
USER user

# Render 会注入 $PORT（默认 10000）。EXPOSE 只是文档性质，真正监听见下面的 CMD
EXPOSE 10000

# 健康检查：本地 docker run 也能判断容器是否可用。
# Render 不用 Dockerfile 的 HEALTHCHECK（它用 Blueprint 里的 healthCheckPath），
# 但保持这条正确，本地和以后换平台都省事。
# start-period 给 ONNX 的 warmup 留时间：小实例上 warmup 可能要几十秒。
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','10000') + '/health', timeout=4)"

# exec 让 uvicorn 直接成为 1 号进程，才能正常收到 SIGTERM（否则停容器要等超时）
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
