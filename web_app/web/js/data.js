/* Data layer: loads the generated benchmark payload once. */
document.documentElement.classList.add('js');

const APP = {
  benchmark: null,
  points: null,
  loadError: null,
  engine: { ok: false, models: {} },
};

const DATASET_NAMES = { hand: '手部', face: '面部', ear: '耳部' };
const SPLIT_NAMES = { grouped: '帧组划分', strict: '严格跨会话', official: '官方划分' };
const METRIC_NAMES = {
  nme: 'NME', nme_median: 'NME 中位数', pck01: 'PCK@0.01', pck02: 'PCK@0.02',
  pck05: 'PCK@0.05', pck10: 'PCK@0.10', auc_pck: 'AUC-PCK', fail10: 'Fail@0.1',
};
const LOWER_BETTER = new Set(['nme', 'nme_median', 'fail10']);
const DETECTION_MODELS = new Set(['faster_rcnn', 'yolov5u', 'yolov8_pose', 'yolo11_pose']);
const DEPLOY = {
  hand: { id: 'yolo11_pose', why: '单阶段关键点回归，无需先检测手掌区域；2.66M 参数，检测定位率 0.999。' },
  face: { id: 'faster_rcnn', why: '面部 12 点 PCK@0.05 最高；检测范式直接回归点位，避免人脸框误差二次传播。' },
  ear: { id: 'vitpose_s', why: '耳部 NME 最低、Fail@0.1 仅 0.55%，在密集小点位上更稳定。' },
};
const MODEL_DESC = {
  yolo11_pose: '单阶段关键点回归，320 分辨率，2.66M 参数。',
  faster_rcnn: 'Keypoint R-CNN：Faster R-CNN 检测框加关键点回归头，320 分辨率。',
  vitpose_s: 'ViT-S/16 骨干加 4 倍反卷积热图头，224 分辨率。',
};
const SPLIT_NOTE = {
  grouped: '帧组划分：按近重复组整组切分，跨划分无哈希距离 ≤6 的图像对。',
  strict: '严格跨会话：整簇留出 383 张测试图，测试到训练最近邻哈希距离最小 76。',
  official: '官方划分：按视频帧随机切分，保留用于泄漏对照。',
};

const fmt = (v, d = 4) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
const fmtPct = (v, d = 1) => (v == null ? '—' : (v * 100).toFixed(d) + '%');
const fmtParams = (v) => (v == null ? '—' : v >= 10 ? v.toFixed(1) + 'M' : v.toFixed(2) + 'M');
const fmtMs = (v) => (v == null ? '—' : v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3));
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function modelMeta(id) {
  return (APP.benchmark?.models || []).find((m) => m.id === id) || { id, name: id, params_M: null, latency_ms: null };
}
function modelDisplay(id) { return modelMeta(id).name; }
function isDetection(id) { return DETECTION_MODELS.has(id); }
function result(ds, split, id) {
  return APP.benchmark?.results?.[ds]?.[split]?.[id] || null;
}
function sortedModels(ds, split, metric = 'pck05') {
  const rows = APP.benchmark?.results?.[ds]?.[split] || {};
  const sign = LOWER_BETTER.has(metric) ? 1 : -1;
  return Object.keys(rows).sort((a, b) => sign * ((rows[a][metric]?.mean ?? 0) - (rows[b][metric]?.mean ?? 0)));
}
function pointMeta(ds, code) {
  const arr = APP.points?.[ds] || [];
  const c = String(code).toUpperCase();
  return arr.find((p) => String(p.code).toUpperCase() === c) || null;
}
function splitAvailability(ds) {
  return Object.keys(APP.benchmark?.results?.[ds] || {});
}

async function loadAppData() {
  try {
    const [bench, points] = await Promise.all([
      fetch('data/benchmark.json', { cache: 'no-store' }).then((r) => { if (!r.ok) throw new Error('benchmark ' + r.status); return r.json(); }),
      fetch('data/points.json', { cache: 'no-store' }).then((r) => { if (!r.ok) throw new Error('points ' + r.status); return r.json(); }),
    ]);
    APP.benchmark = bench;
    APP.points = points;
    return true;
  } catch (err) {
    APP.loadError = err;
    console.error('[data]', err);
    return false;
  }
}

async function checkEngine() {
  try {
    const r = await fetch('api/health', { cache: 'no-store' });
    if (!r.ok) throw new Error(String(r.status));
    const j = await r.json();
    APP.engine = { ok: true, models: j.models || {}, device: j.device || '' };
  } catch (err) {
    APP.engine = { ok: false, models: {}, device: '' };
  }
  updateEngineUI();
  return APP.engine;
}

function updateEngineUI() {
  const ok = APP.engine.ok;
  const ready = ok ? Object.values(APP.engine.models).filter((m) => m && m.ready).length : 0;
  const total = ok ? Object.keys(APP.engine.models).length : 3;
  const label = ok ? `推理就绪 · ${ready}/${total}` : '推理服务未连接';
  document.querySelectorAll('#engineState span, #adminEngine span').forEach((el) => { el.textContent = label; });
  document.querySelectorAll('#demoEngine span').forEach((el) => {
    el.textContent = ok ? '服务就绪' : '服务未连接';
  });
  document.querySelectorAll('#engineState, #demoEngine, #adminEngine, .footer-status').forEach((el) => {
    el.classList.toggle('ok', ok && ready > 0);
    el.classList.toggle('bad', !ok);
  });
  const f = document.getElementById('footerStatus');
  if (f) f.textContent = ok ? `推理服务已连接 · ${APP.engine.device || '本机'}` : '推理服务未连接 · 运行 start.bat 后刷新';
  if (document.querySelector('[data-page="admin-overview"]')?.classList.contains('active') && typeof renderServiceGrid === 'function') renderServiceGrid();
  if (document.querySelector('[data-page="admin-system"]')?.classList.contains('active') && typeof renderSystemInfo === 'function') renderSystemInfo();
}
