"""API 的输入输出契约。独立成文件，路由和文档都从这里引用。"""
from pydantic import BaseModel, Field


class Detection(BaseModel):
    class_id: int = Field(description="类别 id，取值 0~3")
    class_name: str = Field(description="类别名，如 Longitudinal Crack")
    confidence: float = Field(description="置信度 0~1")
    bbox: list[float] = Field(
        description="[x1, y1, x2, y2]，原图像素坐标，左上/右下"
    )


class PredictResponse(BaseModel):
    filename: str = Field(description="上传的文件名")
    detections: list[Detection] = Field(description="检测结果，按置信度降序")
    elapsed_ms: float = Field(description="只算推理耗时，不含网络和图片解码")
