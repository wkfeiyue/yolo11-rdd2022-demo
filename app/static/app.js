/**
 * 前端逻辑：选图 → 显示到 Canvas → 调 /predict → 按返回的 bbox 画框。
 *
 * 关键设计：
 * 1. Canvas 的坐标系统一用“显示尺寸”，后端返回的 bbox 是“原图像素坐标”。
 *    两者不一致，所以每次画框都要乘以 displayScale = canvas.width / naturalWidth。
 * 2. 线宽和字号按 canvas.width 动态计算，避免在小图上框线过粗、大图上过细。
 * 3. conf 滑块的改动不自动重推理，避免每次拖动都发请求；只在下次上传时生效。
 *    （若希望拖动即刷新，把 predict 再调用一次即可，但注意请求频率。）
 */

const fileInput = document.getElementById('file-input');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const resultEl = document.getElementById('result');
const confSlider = document.getElementById('conf');
const confVal = document.getElementById('conf-val');

// 当前显示的图片对象，drawBase 和框坐标换算都要用它
let currentImage = null;
// 最近一次上传的 File，滑块变化后想重推理时复用
let lastFile = null;

confSlider.oninput = () => {
  confVal.textContent = confSlider.value;
};

fileInput.onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  lastFile = file;

  const img = new Image();
  img.onload = () => {
    currentImage = img;

    // 限制显示宽度不超过 800px，保持比例，避免大图撑破页面
    const maxW = 800;
    const displayScale = Math.min(1, maxW / img.naturalWidth);
    canvas.width = Math.round(img.naturalWidth * displayScale);
    canvas.height = Math.round(img.naturalHeight * displayScale);
    canvas.style.display = 'block';

    drawBase();            // 先把原图画上去
    predict(file);         // 再发请求，拿到结果后叠框
  };
  img.src = URL.createObjectURL(file);
};

/** 清空画布并把当前图片按显示尺寸重绘一遍，作为画框的底图 */
function drawBase() {
  if (!currentImage) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);
}

async function predict(file) {
  const form = new FormData();
  form.append('file', file);

  resultEl.textContent = '推理中…';
  try {
    const resp = await fetch(`/predict?conf=${confSlider.value}`, {
      method: 'POST',
      body: form,
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errText}`);
    }
    const data = await resp.json();

    // 重新画底图，清掉上一次的框
    drawBase();

    // 原图坐标 → 显示坐标
    const displayScale = canvas.width / currentImage.naturalWidth;

    // 线宽和字号随画布宽度缩放，保证不同分辨率下视觉一致
    const lineWidth = Math.max(1.5, canvas.width * 0.002);
    const fontSize = Math.max(12, Math.round(canvas.width * 0.018));

    data.detections.forEach((d) => {
      const [x1, y1, x2, y2] = d.bbox.map((v) => v * displayScale);

      // 画框
      ctx.strokeStyle = '#00e676';
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      // 画标签背景（避免文字压在图像亮部看不清）
      const label = `${d.class_name} ${d.confidence.toFixed(2)}`;
      ctx.font = `${fontSize}px sans-serif`;
      const tw = ctx.measureText(label).width;
      const labelH = fontSize + 6;
      const labelY = Math.max(0, y1 - labelH);   // 框太靠上时，标签下移到框内顶部
      ctx.fillStyle = 'rgba(0,0,0,0.65)';
      ctx.fillRect(x1, labelY, tw + 8, labelH);

      // 画文字
      ctx.fillStyle = '#00e676';
      ctx.textBaseline = 'top';
      ctx.fillText(label, x1 + 4, labelY + 3);
    });

    // 下方文字汇总
    const lines = data.detections.map(
      (d) => `  ${d.class_name}  conf=${d.confidence}`
    );
    resultEl.textContent =
      `检测到 ${data.detections.length} 个目标 | 推理耗时 ${data.elapsed_ms} ms\n` +
      (lines.length ? lines.join('\n') : '  （无检测结果，可尝试降低 conf）');
  } catch (err) {
    resultEl.textContent = '请求失败：' + err.message;
  }
}