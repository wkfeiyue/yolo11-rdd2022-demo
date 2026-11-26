# RDD2022 路面病害检测 Demo

[![CI](https://github.com/wkfeiyue/yolo11-rdd2022-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/wkfeiyue/yolo11-rdd2022-demo/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

YOLO 训练的四类路面病害检测模型（D00 纵向裂缝 / D10 横向裂缝 / D20 龟裂 / D40 坑洞），
以 ONNX 格式部署：**FastAPI + ONNX Runtime（纯 CPU）**，前端原生 HTML/Canvas 画框，
可一键部署到 Render。

> 本仓库只做「CPU + ONNX Runtime」的在线 demo。
> 训练、评测与 TensorRT FP16 部署（PyTorch 版）见 **[yolo11-rdd2022-Models](https://github.com/wkfeiyue/yolo11-rdd2022-Models)**。

> **演示地址**：部署到 Render 后填入，形如 `https://<服务名>.onrender.com`
>
> 免费实例闲置 15 分钟会休眠，**首次访问需要等约 1 分钟**冷启动，属正常现象。

## 效果

<!--
把一张检测结果截图放到 docs/screenshot.png，然后删掉下面这行的注释即可。
建议同时截一张“原图 vs 带框结果”的对比，比单张图更有说服力。
![检测结果](docs/screenshot.png)
-->

截图待补（`docs/screenshot.png`）。

## 特性

- **纯 CPU 推理**：onnxruntime（CPU）,镜像里没有 torch，构建和启动都快
- **后处理在 Python 侧**：模型按 `nms=False` 导出，letterbox / NMS / 坐标还原全部用 numpy 实现，不依赖 opencv、torchvision
- **按类别做 NMS**：坑洞和裂缝天然重叠，类无关的 NMS 会互相压制
- **前端零框架**：Canvas 按显示比例换算 bbox，线宽字号随画布缩放
- **面向小实例做了防护**：上传体积上限、像素上限、EXIF 方向修正、单实例串行推理（超时返回 503）
- **工程化**：多阶段 Docker 构建、非 root 运行、健康检查、pytest + GitHub Actions

## 快速开始

### Docker（推荐，与线上一致）

```bash
docker build -t rdd-demo .
docker run --rm -e PORT=10000 -p 10000:10000 rdd-demo
# 打开 http://127.0.0.1:10000
```

### 本地直跑

```bash
# Python 3.10+
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000 ，接口文档在 /docs
```

模型默认取仓库根目录的 `best_sim.onnx`，已随仓库提交，无需额外下载。
需要换模型时用环境变量指定：

```bash
MODEL_PATH=/path/to/your_model.onnx uvicorn app.main:app --port 8000
```

## 接口

| 端点 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 前端页面 |
| `/predict` | POST | 上传图片（multipart），返回检测结果 JSON |
| `/health` | GET | 健康检查，返回 `{"status":"ok"}`，不触发推理 |
| `/docs` | GET | FastAPI 自动生成的 Swagger UI |

`/predict` 的 query 参数 `conf` 控制置信度阈值，取值范围 0~1，默认 `0.25`。

```bash
curl -X POST "http://127.0.0.1:10000/predict?conf=0.25" \
     -F "file=@road.jpg"
```

```json
{
  "filename": "road.jpg",
  "detections": [
    {
      "class_id": 3,
      "class_name": "Pothole",
      "confidence": 0.8731,
      "bbox": [312.5, 480.0, 401.2, 560.7]
    }
  ],
  "elapsed_ms": 187.4
}
```

出错时的状态码：

| 状态码 | 含义 |
|---|---|
| 400 | 文件为空 / 不是有效图片 |
| 413 | 超过上传体积上限（默认 10MB）或像素上限（默认 2400 万） |
| 422 | `conf` 参数越界 |
| 503 | 上一张图还在推理（单实例串行），带 `Retry-After` |

## 项目结构

```
.
├── app/
│   ├── __init__.py
│   ├── main.py              # 应用入口：创建 app、初始化引擎、挂载路由
│   ├── schemas.py           # Pydantic 模型，API 输入输出契约
│   ├── routers/
│   │   ├── predict.py       # POST /predict（含体积/像素/并发防护）
│   │   └── health.py        # GET /health
│   ├── core/
│   │   └── inference.py     # 推理核心：session、letterbox、NMS、后处理
│   └── static/
│       ├── index.html
│       └── app.js
├── tests/                   # pytest：推理契约 + HTTP 契约
├── .github/workflows/ci.yml # CI：pytest + docker build + 容器冒烟
├── best_sim.onnx           # 模型权重（10.5MB，直接入库，不用 LFS）
├── Dockerfile
├── render.yaml              # Render Blueprint
├── requirements.txt         # 生产依赖（精确锁定）
└── requirements-dev.txt     # 测试依赖
```

## 模型说明

| class_id | 代号 | 中文 | English |
|---|---|---|---|
| 0 | D00 | 纵向裂缝 | Longitudinal Crack |
| 1 | D10 | 横向裂缝 | Transverse Crack |
| 2 | D20 | 龟裂 | Alligator Crack |
| 3 | D40 | 坑洞 | Pothole |

- **训练数据**：RDD2022（CRDDC'2022 挑战赛多国路面病害数据集）
- **模型**：Ultralytics YOLO 训练后导出 ONNX（`nms=False`，`imgsz=640`）
- **导出环境**：ONNX 元信息里记录的 producer 是 `pytorch 2.0.1`
- **输入**：`(1, 3, 640, 640)` float32，RGB，归一化到 0~1（已实机核对模型文件）
- **输出**：`(1, 4+4, 8400)`，通道维是 `[cx, cy, w, h, cls0..cls3]`
- **类别顺序必须和训练时一致**，否则框对、标签全错。`app/core/inference.py` 的
  `CLASSES` 与模型输出的类别数不一致时会**在启动阶段直接报错**，不会静默错标。

导出命令（供复现）：

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=12 nms=False simplify=True
```

> 注：导出的权重是否可直接再分发，取决于 Ultralytics 的 AGPL-3.0 条款，见 [NOTICE.md](NOTICE.md)。

## 局限性

这不是一个可以直接上生产巡检系统的模型，明确说明边界：

- **数据范围**：RDD2022 以日本、印度、捷克等国的路面为主，训练分布与目标路段差异越大，效果越不可靠。
- **类别不均衡**：坑洞（D40）样本相对少，召回通常最低；裂缝细长，在 640 输入下容易漏检。
- **场景未充分覆盖**：夜间、雨天、强烈反光、阴影、施工遮挡下效果明显下降。
- **只输出框**：不做像素级分割，也不给裂缝长度/面积/严重程度等工程指标。
- **性能**：Render 免费层只有 0.1 vCPU，单张图推理是**秒级到十几秒**，不是实时。想要交互流畅请升级实例或改用 GPU。

若用于论文或对外汇报，请同时报告数据集分布与失败案例，不要只放最好看的那张图。

## 部署到 Render

### 方式一：Blueprint（推荐，配置随仓库走）

1. 把仓库推到 GitHub；
2. Render 控制台 → **New** → **Blueprint** → 选择该仓库；
3. Render 读 `render.yaml` 自动创建服务，健康检查路径 `/health` 已配好。

### 方式二：手动创建 Web Service

1. Render 控制台 → **New** → **Web Service** → 选择仓库；
2. Language 会自动识别为 **Docker**（Dockerfile 在仓库根目录）；
3. **Health Check Path** 填 `/health`；
4. 其余默认，Create。

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `PORT` | 由 Render 注入（10000） | **不要手动设置**，Dockerfile 读的是 `${PORT:-10000}` |
| `MODEL_PATH` | `/app/best_sim.onnx` | 模型路径 |
| `ORT_NUM_THREADS` | `1` | ONNX Runtime 线程数，小实例保持 1 |
| `MAX_UPLOAD_MB` | `10` | 单次上传体积上限 |
| `MAX_PIXELS` | `24000000` | 解码后像素上限，防内存打爆 |

### 免费层注意事项

- **512MB RAM / 0.1 vCPU**，15 分钟无流量 spin down，冷启动约 1 分钟；
- 模型在启动时 warmup，冷启动那一次会额外慢几秒；
- 免费层随时可能被重启，**不要把它当稳定 API**；
- 如果这个 demo 要放进简历/作品集，建议升到 Starter（约 512MB / 0.5 CPU，不休眠），
  体验差别非常明显。

## 开发与测试

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

CI（`.github/workflows/ci.yml`）会做两件事：跑 pytest；`docker build` 并把容器跑起来请求一次
`/health`——后者能拦住 `COPY` 路径写错、端口写错这类只在构建时才暴露的问题。

## 引用

如果本 demo 或模型对你的研究有帮助，请引用：

- Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022).
  *RDD2022: A multi-national image dataset for automatic road damage detection.*
  [arXiv:2209.08538](https://arxiv.org/abs/2209.08538)
- Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Sekimoto, Y. (2024).
  *RDD2022: a multi-national image dataset for automatic road damage detection.*
  Geoscience Data Journal, 11, 846–862. [doi:10.1002/gdj3.260](https://doi.org/10.1002/gdj3.260)

## License

- **代码**：AGPL-3.0（见 [LICENSE](LICENSE)）
- **模型权重**：由 Ultralytics YOLO 训练导出，同受 AGPL-3.0 约束
- **训练数据**：RDD2022，版权归各来源方，仅引用不随仓库分发

第三方组件与数据的完整声明见 [NOTICE.md](NOTICE.md)。
若你需要闭源商用，请先向 Ultralytics 获取企业许可，或换用非 AGPL 的检测框架重新训练。

---

### English summary

A small inference demo: RDD2022 road-damage detection (4 classes) with a YOLO model
exported to ONNX, served by FastAPI + ONNX Runtime on CPU, with a framework-free
Canvas frontend. Deploys to Render via the included `render.yaml`. Model weights are
subject to Ultralytics' AGPL-3.0 license; see [NOTICE.md](NOTICE.md).
