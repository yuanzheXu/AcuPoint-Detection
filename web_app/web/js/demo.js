/* Workbench: image intake, canvas overlay, inference client. */
const Demo = {
  modality: 'hand',
  img: null,
  imgName: '',
  isSample: false,
  sample: null,
  points: [],
  selected: null,
  hover: null,
  threshold: 0.2,
  showLabels: true,
  showConf: true,
  showGrid: false,
  onlyVisible: false,
  zoom: 1,
  panX: 0,
  panY: 0,
  cw: 0,
  ch: 0,
  dpr: 1,
  loading: false,
  reqSeq: 0,
  fallback: false,
  meta: null,
  animStart: 0,
  dragging: null,
  stream: null,
  initialized: false,
};

const $ = (id) => document.getElementById(id);

function initDemo() {
  if (Demo.initialized) return;
  Demo.initialized = true;
  const canvas = $('scene');
  const stage = $('stage');
  const ro = new ResizeObserver(() => resizeScene());
  ro.observe(stage);
  resizeScene();

  // modality
  document.querySelectorAll('#demoModality .modality-item').forEach((btn) => {
    btn.addEventListener('click', () => setModality(btn.dataset.modality));
  });

  $('btnUpload').addEventListener('click', () => $('fileInput').click());
  $('fileInput').addEventListener('change', (e) => {
    const f = e.target.files?.[0];
    if (f) loadFile(f);
    e.target.value = '';
  });
  $('dropzone').addEventListener('click', () => $('fileInput').click());
  $('btnSample').addEventListener('click', openSamplePicker);
  $('btnCamera').addEventListener('click', startCamera);

  const stageEl = $('stage');
  ['dragenter', 'dragover'].forEach((ev) => stageEl.addEventListener(ev, (e) => {
    e.preventDefault();
    $('dropzone')?.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach((ev) => stageEl.addEventListener(ev, (e) => {
    e.preventDefault();
    $('dropzone')?.classList.remove('dragover');
  }));
  stageEl.addEventListener('drop', (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f && f.type.startsWith('image/')) loadFile(f);
  });

  $('threshold').addEventListener('input', (e) => {
    Demo.threshold = parseFloat(e.target.value);
    $('thresholdOut').textContent = Demo.threshold.toFixed(2);
    renderResults();
    draw();
  });
  $('showLabels').addEventListener('change', (e) => { Demo.showLabels = e.target.checked; draw(); });
  $('showConf').addEventListener('change', (e) => { Demo.showConf = e.target.checked; draw(); });
  $('showGrid').addEventListener('change', (e) => { Demo.showGrid = e.target.checked; draw(); });
  $('onlyVisible').addEventListener('change', (e) => { Demo.onlyVisible = e.target.checked; renderResults(); });

  $('btnZoomIn').addEventListener('click', () => zoomBy(1.35));
  $('btnZoomOut').addEventListener('click', () => zoomBy(1 / 1.35));
  $('btnFit').addEventListener('click', fitView);
  $('btnExport').addEventListener('click', exportAnnotation);

  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointerleave', () => { Demo.hover = null; hideTip(); draw(); });
  canvas.addEventListener('wheel', onWheel, { passive: false });
  canvas.addEventListener('dblclick', () => zoomBy(1.6));

  window.addEventListener('resize', () => {
    if (!Demo.img) return;
    fitStageHeight();
    resizeScene();
  });
  window.addEventListener('keydown', (e) => {
    if (!document.querySelector('[data-page="demo"]').classList.contains('active')) return;
    if (e.target.matches('input,select,textarea')) return;
    if (e.key === 'f' || e.key === 'F') fitView();
    if (e.key === '+' || e.key === '=') zoomBy(1.3);
    if (e.key === '-') zoomBy(1 / 1.3);
  });

  $('btnShoot').addEventListener('click', shootCamera);
  $('btnCamClose').addEventListener('click', stopCamera);
  updateModalityUI();
}


function fitStageHeight() {
  const stage = $('stage');
  if (!stage) return;
  if (!Demo.img) {
    stage.style.height = '';
    stage.style.minHeight = '';
    return;
  }
  const w = stage.clientWidth || 720;
  const h = Math.max(340, Math.min(660, w * Demo.img.naturalHeight / Demo.img.naturalWidth));
  stage.style.height = Math.round(h) + 'px';
  stage.style.minHeight = '0';
}

function buildBackdrop(img) {
  try {
    const c = document.createElement('canvas');
    c.width = 360; c.height = 360;
    const ctx = c.getContext('2d');
    const s = Math.max(c.width / img.naturalWidth, c.height / img.naturalHeight);
    const w = img.naturalWidth * s, h = img.naturalHeight * s;
    ctx.filter = 'blur(16px)';
    ctx.drawImage(img, (c.width - w) / 2, (c.height - h) / 2, w, h);
    return c;
  } catch (e) { return null; }
}

function resizeScene() {
  const canvas = $('scene');
  if (!canvas) return;
  const stage = $('stage');
  const rect = stage.getBoundingClientRect();
  Demo.cw = Math.max(1, rect.width);
  Demo.ch = Math.max(1, rect.height);
  Demo.dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(Demo.cw * Demo.dpr);
  canvas.height = Math.round(Demo.ch * Demo.dpr);
  canvas.style.width = Demo.cw + 'px';
  canvas.style.height = Demo.ch + 'px';
  draw();
}

function fitView() {
  Demo.zoom = 1;
  Demo.panX = 0;
  Demo.panY = 0;
  draw();
}

function zoomBy(factor, cx = Demo.cw / 2, cy = Demo.ch / 2) {
  if (!Demo.img) return;
  const before = viewTransform();
  const ix = (cx - before.ox) / before.scale;
  const iy = (cy - before.oy) / before.scale;
  Demo.zoom = Math.max(0.5, Math.min(6, Demo.zoom * factor));
  const after = viewTransform();
  Demo.panX += cx - (after.ox + ix * after.scale);
  Demo.panY += cy - (after.oy + iy * after.scale);
  draw();
}

function viewTransform() {
  if (!Demo.img) return { scale: 1, ox: 0, oy: 0 };
  const base = Math.min(Demo.cw / Demo.img.naturalWidth, Demo.ch / Demo.img.naturalHeight);
  const scale = base * Demo.zoom;
  const ox = (Demo.cw - Demo.img.naturalWidth * scale) / 2 + Demo.panX;
  const oy = (Demo.ch - Demo.img.naturalHeight * scale) / 2 + Demo.panY;
  return { scale, ox, oy };
}

function imgRect() {
  const { scale, ox, oy } = viewTransform();
  return { x: ox, y: oy, w: Demo.img.naturalWidth * scale, h: Demo.img.naturalHeight * scale, scale };
}

function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

function visiblePoints() {
  return Demo.points.filter((p) => (p.conf == null ? true : p.conf >= Demo.threshold));
}

function rankedPoints() {
  return Demo.points.slice().sort((a, b) => (b.conf == null ? 1 : b.conf) - (a.conf == null ? 1 : a.conf));
}

function confKey(conf) {
  if (conf == null) return 'gt';
  if (conf >= 0.8) return 'high';
  if (conf >= 0.5) return 'mid';
  return 'low';
}
function confPct(conf) {
  return conf == null ? '—' : Math.round(conf * 100) + '%';
}
function confLevel(conf) {
  return { high: '高', mid: '中', low: '低', gt: '人工' }[confKey(conf)];
}
const CONF_INK = { high: '#8FD3AE', mid: '#E6BB68', low: '#EF9B87', gt: '#CFC6B4' };

function draw() {
  const canvas = $('scene');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(Demo.dpr, 0, 0, Demo.dpr, 0, 0);
  ctx.clearRect(0, 0, Demo.cw, Demo.ch);
  ctx.fillStyle = '#211F1A';
  ctx.fillRect(0, 0, Demo.cw, Demo.ch);
  if (!Demo.img) return;
  if (Demo.backdrop) {
    ctx.globalAlpha = .55;
    ctx.drawImage(Demo.backdrop, 0, 0, Demo.cw, Demo.ch);
    ctx.globalAlpha = 1;
    ctx.fillStyle = 'rgba(20,18,14,.22)';
    ctx.fillRect(0, 0, Demo.cw, Demo.ch);
  }

  const r = imgRect();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(Demo.img, r.x, r.y, r.w, r.h);
  ctx.strokeStyle = 'rgba(60,52,38,.18)';
  ctx.lineWidth = 1;
  ctx.strokeRect(r.x + .5, r.y + .5, r.w - 1, r.h - 1);

  if (Demo.showGrid) {
    ctx.save();
    ctx.strokeStyle = 'rgba(247,243,234,.55)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 10; i++) {
      const x = r.x + (r.w * i) / 10;
      const y = r.y + (r.h * i) / 10;
      ctx.beginPath(); ctx.moveTo(x, r.y); ctx.lineTo(x, r.y + r.h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(r.x, y); ctx.lineTo(r.x + r.w, y); ctx.stroke();
    }
    ctx.restore();
  }

  const pts = visiblePoints();
  const ranked = rankedPoints();
  const rank = new Map(ranked.map((p, i) => [p.code, i + 1]));
  const now = performance.now();
  const labels = [];
  ctx.font = '500 10.5px "Microsoft YaHei", system-ui, sans-serif';

  pts.forEach((p, i) => {
    const t = Demo.animStart ? Math.min(1, Math.max(0, (now - Demo.animStart - i * 65) / 340)) : 1;
    if (t <= 0) return;
    const e = easeOut(t);
    const x = r.x + p.x * r.w;
    const y = r.y + p.y * r.h;
    const selected = Demo.selected === p.code;
    const hover = Demo.hover === p.code;
    const baseR = Math.max(7, Math.min(12, r.w * 0.013));
    const rad = baseR * e;
    const ck = confKey(p.conf);

    // halo, tinted by confidence level
    ctx.beginPath();
    ctx.arc(x, y, rad * (hover || selected ? 2.5 : 1.9), 0, Math.PI * 2);
    ctx.fillStyle = selected ? 'rgba(173,130,57,.22)'
      : ck === 'high' ? 'rgba(62,122,94,.2)'
        : ck === 'mid' ? 'rgba(173,130,57,.2)'
          : 'rgba(166,56,43,.18)';
    ctx.fill();

    // pin with rank number
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = selected ? '#AD8239' : '#B23A2C';
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, rad * 0.24);
    ctx.strokeStyle = '#FFFDF7';
    ctx.stroke();
    ctx.fillStyle = '#FFFDF7';
    ctx.font = `600 ${Math.max(7.5, Math.min(9.5, rad * 0.95))}px "Bahnschrift", "Microsoft YaHei", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(rank.get(p.code) || i + 1), x, y + .5);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';

    if (Demo.showLabels) {
      const meta = pointMeta(Demo.modality, p.code);
      const name = meta && !String(meta.name).includes('点位') ? meta.name : '';
      const no = String(rank.get(p.code) || i + 1).padStart(2, '0');
      const text = name ? `${no} ${p.code} ${name}` : `${no} ${p.code}`;
      const conf = p.conf != null && Demo.showConf ? confPct(p.conf) : '';
      labels.push({ p, x, y, text, conf, ck, selected, hover, e });
    }
  });

  // dense scenes: fixed label column on the right edge
  if (labels.length > 6) {
    const pad = 6;
    const items = labels.slice().sort((a, b) => a.y - b.y);
    ctx.font = '500 10.5px "Microsoft YaHei", system-ui, sans-serif';
    const tw = Math.max(...items.map((L) => ctx.measureText(L.text).width));
    const cw = Demo.showConf ? Math.max(24, ...items.map((L) => ctx.measureText(L.conf || '').width + 8)) : 0;
    const bw = tw + cw + pad * 2 + 4;
    const bh = 18;
    const colX = Math.max(r.x + 4, r.x + r.w - bw - 40);
    const step = Math.min(20, (r.h - 16) / items.length);
    const startY = Math.max(r.y + 6, Math.min(items[0].y - step, r.y + r.h - step * items.length - 6));
    items.forEach((L, i) => {
      const by = startY + i * step;
      ctx.save();
      ctx.globalAlpha = L.e;
      ctx.beginPath();
      ctx.moveTo(L.x + 7, L.y);
      ctx.lineTo(L.x > colX ? colX : colX + bw, by + bh / 2);
      ctx.strokeStyle = 'rgba(28,26,22,.32)';
      ctx.lineWidth = 0.8;
      ctx.stroke();
      for (let j = 0; j < L.e * 3; j++) {
        const t = j / 3;
        ctx.beginPath();
        ctx.arc(L.x + (colX - L.x) * t, L.y + (by + bh / 2 - L.y) * t, 1.2, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(28,26,22,.4)';
        ctx.fill();
      }
      ctx.fillStyle = L.selected ? 'rgba(139,99,34,.95)' : (L.hover ? 'rgba(28,26,22,.96)' : 'rgba(28,26,22,.86)');
      roundRect(ctx, colX, by, bw, bh, 2);
      ctx.fill();
      ctx.fillStyle = '#F9F5EA';
      ctx.font = '600 9.5px "Bahnschrift", "Microsoft YaHei", sans-serif';
      ctx.textBaseline = 'middle';
      ctx.fillText(L.text, colX + pad, by + bh / 2 + .5);
      if (L.conf) {
        ctx.fillStyle = CONF_INK[L.ck] || 'rgba(249,245,234,.62)';
        ctx.font = '600 9.5px "Bahnschrift", sans-serif';
        ctx.fillText(L.conf, colX + bw - pad, by + bh / 2 + .5);
      }
      ctx.restore();
    });
    ctx.textBaseline = 'alphabetic';
    if (Demo.animStart && performance.now() - Demo.animStart < 900 + pts.length * 65) requestAnimationFrame(draw);
    return;
  }

  // sparse scenes: collision-aware free labels
  const placed = [];
  const pad = 6;
  labels.sort((a, b) => a.y - b.y).forEach((L) => {
    ctx.font = '500 10.5px "Microsoft YaHei", system-ui, sans-serif';
    const tw = ctx.measureText(L.text).width;
    const cw = L.conf ? ctx.measureText(L.conf).width + 10 : 0;
    const w = tw + cw + pad * 2 + (L.conf ? 4 : 0);
    const h = 20;
    let bx = L.x + 15;
    let by = L.y - h / 2;
    if (bx + w > r.x + r.w - 4) bx = L.x - 15 - w;
    if (bx < r.x + 4) bx = r.x + 4;
    by = Math.max(r.y + 4, Math.min(by, r.y + r.h - h - 4));
    let guard = 0;
    while (placed.some((b) => Math.abs(b.y - by) < h + 2 && bx < b.x + b.w && bx + w > b.x) && guard < 10) {
      by += h + 3;
      if (by + h > r.y + r.h - 4) by = Math.max(r.y + 4, by - (h + 3) * (guard + 2));
      guard++;
    }
    placed.push({ x: bx, y: by, w, h });
    const alpha = L.e;
    ctx.save();
    ctx.globalAlpha = alpha;

    // leader
    ctx.beginPath();
    ctx.moveTo(L.x + (bx > L.x ? 7 : -7), L.y);
    ctx.lineTo(bx > L.x ? bx : bx + w, by + h / 2);
    ctx.strokeStyle = 'rgba(28,26,22,.35)';
    ctx.lineWidth = 0.8;
    ctx.stroke();

    // box
    const bg = L.selected ? 'rgba(139,99,34,.94)' : (L.hover ? 'rgba(28,26,22,.96)' : 'rgba(28,26,22,.86)');
    ctx.fillStyle = bg;
    roundRect(ctx, bx, by, w, h, 2);
    ctx.fill();

    ctx.fillStyle = '#F9F5EA';
    ctx.font = '600 10px "Bahnschrift", "Microsoft YaHei", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(L.text, bx + pad, by + h / 2 + .5);
    if (L.conf) {
      ctx.fillStyle = CONF_INK[L.ck] || 'rgba(249,245,234,.62)';
      ctx.font = '600 9.5px "Bahnschrift", sans-serif';
      ctx.fillText(L.conf, bx + w - pad, by + h / 2 + .5);
    }
    ctx.restore();
  });
  ctx.textBaseline = 'alphabetic';

  if (Demo.animStart && performance.now() - Demo.animStart < 900 + pts.length * 65) {
    requestAnimationFrame(draw);
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function toCanvasPoint(ev) {
  const rect = $('scene').getBoundingClientRect();
  return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
}

function hitTest(cx, cy) {
  if (!Demo.img) return null;
  const r = imgRect();
  let best = null, bestD = 18;
  visiblePoints().forEach((p) => {
    const x = r.x + p.x * r.w, y = r.y + p.y * r.h;
    const d = Math.hypot(cx - x, cy - y);
    if (d < bestD) { bestD = d; best = p; }
  });
  return best;
}

function onPointerDown(ev) {
  if (!Demo.img) return;
  $('scene').setPointerCapture?.(ev.pointerId);
  Demo.dragging = { x: ev.clientX, y: ev.clientY, panX: Demo.panX, panY: Demo.panY, moved: false };
}

function onPointerMove(ev) {
  if (!Demo.img) return;
  const p = toCanvasPoint(ev);
  if (Demo.dragging) {
    const dx = ev.clientX - Demo.dragging.x;
    const dy = ev.clientY - Demo.dragging.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) Demo.dragging.moved = true;
    if (Demo.dragging.moved) {
      Demo.panX = Demo.dragging.panX + dx;
      Demo.panY = Demo.dragging.panY + dy;
      $('scene').classList.add('dragging');
      draw();
    }
    return;
  }
  const hit = hitTest(p.x, p.y);
  const code = hit ? hit.code : null;
  if (code !== Demo.hover) {
    Demo.hover = code;
    draw();
  }
  $('scene').classList.toggle('pointing', !!hit);
  if (hit) {
    const meta = pointMeta(Demo.modality, hit.code);
    const confText = hit.conf != null ? ` · ${confLevel(hit.conf)} ${confPct(hit.conf)}` : '';
    showTip(ev.clientX, ev.clientY, `${hit.code}${meta && !String(meta.name).includes('点位') ? ' · ' + meta.name : ''}${confText}`);
  } else hideTip();
}

function onPointerUp(ev) {
  if (!Demo.dragging) return;
  const wasDrag = Demo.dragging.moved;
  Demo.dragging = null;
  $('scene').classList.remove('dragging');
  if (wasDrag) return;
  const p = toCanvasPoint(ev);
  const hit = hitTest(p.x, p.y);
  if (hit) selectPoint(hit.code);
}

function onWheel(ev) {
  if (!Demo.img) return;
  ev.preventDefault();
  const p = toCanvasPoint(ev);
  const factor = Math.exp(-ev.deltaY * 0.0014);
  const before = viewTransform();
  const ix = (p.x - before.ox) / before.scale;
  const iy = (p.y - before.oy) / before.scale;
  Demo.zoom = Math.max(0.5, Math.min(6, Demo.zoom * factor));
  const after = viewTransform();
  Demo.panX += (p.x - (after.ox + ix * after.scale));
  Demo.panY += (p.y - (after.oy + iy * after.scale));
  draw();
}

/* ---------- image intake ---------- */
function setImage(img, name, opts = {}) {
  Demo.reqSeq++;
  Demo.loading = false;
  $('stageLoading').hidden = true;
  Demo.img = img;
  Demo.backdrop = buildBackdrop(img);
  Demo.imgName = name;
  Demo.isSample = !!opts.isSample;
  Demo.sample = opts.sample || null;
  Demo.points = [];
  Demo.selected = null;
  Demo.hover = null;
  Demo.fallback = false;
  Demo.meta = null;
  Demo.zoom = 1; Demo.panX = 0; Demo.panY = 0;
  $('stageEmpty').hidden = true;
  $('stageView').hidden = false;
  const sideLabel = opts.sample?.side === 'dorsum' ? '手背' : opts.sample?.side === 'palm' ? '手心' : '';
  $('stageFile').textContent = opts.isSample ? `测试样张 · ${DATASET_NAMES[Demo.modality]}${sideLabel ? ' · ' + sideLabel : ''}` : name;
  $('stageBadge').hidden = false;
  $('stageBadge').textContent = opts.isSample ? '测试样张' : '上传图像';
  $('stageMeta').innerHTML = `<span>${img.naturalWidth} × ${img.naturalHeight} px</span><span>${esc(name)}</span>`;
  renderResults();
  renderDetail(null);
  fitStageHeight();
  resizeScene();
  if (opts.isSample) showCanvasPlaceholder();
}

function showCanvasPlaceholder() {
  // canvas draws image once loaded; nothing else needed
  draw();
}

function loadFile(file) {
  if (!file.type.startsWith('image/')) { toast('请选择图片文件', 'error'); return; }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    setImage(img, file.name);
    predictCurrent();
  };
  img.onerror = () => { URL.revokeObjectURL(url); toast('图片读取失败', 'error'); };
  img.src = url;
}

function loadSample(modality, index = 0) {
  const list = APP.benchmark?.samples?.[modality] || [];
  if (!list.length) { toast('样张数据未加载', 'error'); return; }
  const sample = list[index % list.length];
  const img = new Image();
  img.onload = () => {
    setModality(modality, { silent: true });
    setImage(img, sample.file.split('/').pop(), { isSample: true, sample });
    predictCurrent();
  };
  img.onerror = () => toast('样张载入失败', 'error');
  img.src = sample.file;
}

async function predictCurrent() {
  if (!Demo.img) return;
  const seq = ++Demo.reqSeq;
  const modality = Demo.modality;
  const reqImg = Demo.img;
  Demo.loading = true;
  $('stageLoading').hidden = false;
  $('stageLoading').querySelector('span').textContent = '模型推理中';
  const blob = await imageToBlob(reqImg);
  const fd = new FormData();
  fd.append('file', blob, Demo.imgName || 'image.jpg');
  const t0 = performance.now();
  try {
    const res = await fetch(`api/predict?modality=${encodeURIComponent(modality)}`, { method: 'POST', body: fd });
    const json = await res.json().catch(() => ({}));
    if (res.status === 401) {
      if (typeof Auth !== 'undefined') Auth.toLogin();
      throw new Error('登录已过期，请重新登录');
    }
    if (!res.ok) throw new Error(json.detail || `HTTP ${res.status}`);
    if (seq !== Demo.reqSeq) return;
    Demo.points = (json.points || []).map((p) => ({
      code: p.code, name: p.name || '', x: p.x, y: p.y, conf: p.conf,
    }));
    Demo.meta = json;
    Demo.fallback = false;
    Demo.selected = null;
    Demo.animStart = performance.now();
    const wall = performance.now() - t0;
    $('resultTime').textContent = `${Math.round(json.latency_ms ?? wall)} ms`;
    $('stageMeta').innerHTML = `<span>${reqImg.naturalWidth} × ${reqImg.naturalHeight} px</span>`;
    renderResults();
    renderDetail(null);
    draw();
    if (!Demo.points.length) toast('未检测到点位，可尝试更换图片或调整阈值', 'error');
  } catch (err) {
    if (seq !== Demo.reqSeq) return;
    handlePredictError(err);
  } finally {
    if (seq === Demo.reqSeq) {
      Demo.loading = false;
      $('stageLoading').hidden = true;
    }
  }
}

function handlePredictError(err) {
  console.warn('[predict]', err);
  const sample = Demo.sample;
  if (Demo.isSample && sample?.points?.length) {
    Demo.points = sample.points.filter((p) => p.v).map((p) => ({
      code: p.name, x: p.x, y: p.y, conf: null,
    }));
    Demo.fallback = true;
    Demo.animStart = performance.now();
    Demo.selected = null;
    $('stageBadge').textContent = '参考标注 · 模型未就绪';
    $('resultTime').textContent = 'GT';
    renderResults();
    renderDetail(null);
    draw();
    toast(`推理服务未就绪，当前显示人工标注。${err.message || ''}`, 'error');
  } else {
    Demo.points = [];
    renderResults();
    draw();
    toast(`识别失败：${err.message || '未知错误'}。请确认 start.bat 已运行。`, 'error');
  }
}

function imageToBlob(img) {
  return new Promise((resolve) => {
    const c = document.createElement('canvas');
    const max = 1600;
    const s = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
    c.width = Math.round(img.naturalWidth * s);
    c.height = Math.round(img.naturalHeight * s);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    c.toBlob((b) => resolve(b), 'image/jpeg', 0.92);
  });
}

/* ---------- results UI ---------- */
function renderResults() {
  const list = $('resultList');
  const summary = $('resultSummary');
  const ranked = rankedPoints();
  const shown = Demo.onlyVisible
    ? ranked.filter((p) => p.conf == null || p.conf >= Demo.threshold)
    : ranked;
  const visible = visiblePoints().length;
  const all = Demo.points.length;
  if (!all) {
    $('resultCount').textContent = Demo.img ? '未识别到点位' : '等待输入';
    if (summary) { summary.hidden = true; summary.innerHTML = ''; }
    list.innerHTML = `<div class="result-empty"><p>${Demo.img ? '模型没有返回点位。可降低置信度阈值，或换一张更清晰的图片。' : '载入照片后，这里会列出该部位的全部点位与置信度。'}</p></div>`;
    return;
  }
  $('resultCount').textContent = `${visible} / ${all} 个点位` + (Demo.fallback ? ' · 人工标注' : '');

  const confs = ranked
    .filter((p) => p.conf != null && p.conf >= Demo.threshold)
    .map((p) => p.conf);
  const avg = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null;
  const counts = { high: 0, mid: 0, low: 0, gt: 0 };
  ranked.forEach((p) => { counts[confKey(p.conf)]++; });
  if (summary) {
    summary.hidden = false;
    summary.innerHTML = `
      <div class="rs-main"><span>平均置信度</span><b class="num">${confPct(avg)}</b></div>
      <div class="rs-levels">
        <span class="conf-pill conf-high">高 ${counts.high}</span>
        <span class="conf-pill conf-mid">中 ${counts.mid}</span>
        <span class="conf-pill conf-low">低 ${counts.low}</span>
        ${counts.gt ? `<span class="conf-pill conf-gt">人工 ${counts.gt}</span>` : ''}
      </div>
      <div class="rs-threshold">阈值 ${Demo.threshold.toFixed(2)} · 图中显示 ${visible} 点</div>`;
  }

  if (!shown.length) {
    list.innerHTML = `<div class="result-empty"><p>当前阈值下没有点位。降低阈值或关闭「仅列出超过阈值的点」。</p></div>`;
    return;
  }

  list.innerHTML = shown.map((p) => {
    const meta = pointMeta(Demo.modality, p.code);
    const name = meta && !String(meta.name).includes('点位') ? meta.name : (meta?.zone || '点位');
    const ck = confKey(p.conf);
    const dim = p.conf != null && p.conf < Demo.threshold;
    const rank = ranked.findIndex((q) => q.code === p.code) + 1;
    const w = p.conf == null ? 100 : Math.max(2, p.conf * 100);
    return `<button class="result-item ${Demo.selected === p.code ? 'active' : ''} ${dim ? 'dim' : ''}" data-code="${esc(p.code)}" title="${dim ? '低于当前阈值，图中未显示' : ''}">
      <span class="ri-rank num">${String(rank).padStart(2, '0')}</span>
      <span class="ri-code">${esc(p.code)}</span>
      <span class="ri-main"><span class="ri-name">${esc(name)}</span><span class="ri-bar"><i style="width:${w}%"></i></span></span>
      <span class="ri-conf"><b class="num">${p.conf == null ? 'GT' : confPct(p.conf)}</b><span class="conf-pill conf-${ck}">${confLevel(p.conf)}</span></span>
    </button>`;
  }).join('');
  list.querySelectorAll('.result-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      const code = btn.dataset.code;
      selectPoint(code);
      const p = Demo.points.find((q) => q.code === code);
      if (p) focusPoint(p);
    });
  });
}

function selectPoint(code) {
  Demo.selected = Demo.selected === code ? null : code;
  renderResults();
  const p = Demo.points.find((q) => q.code === code);
  renderDetail(p || null);
  draw();
}

function renderDetail(p) {
  const el = $('pointDetail');
  if (!p) {
    el.innerHTML = `<span class="panel-title">点位说明</span><div class="detail-empty">点击左侧列表或图中的点位查看详情。</div>`;
    return;
  }
  const meta = pointMeta(Demo.modality, p.code) || { code: p.code, name: p.code, location: '—', how: '—', indication: '—' };
  const isHand = Demo.modality === 'hand';
  const ck = confKey(p.conf);
  const conf = p.conf == null ? '人工标注' : confPct(p.conf);
  const dimNote = p.conf != null && p.conf < Demo.threshold ? '当前阈值下未在图中显示。' : '';
  const confNote = (p.conf == null
    ? '该点为数据集人工标注，不是模型输出。'
    : Demo.modality === 'face' || Demo.modality === 'ear'
      ? '面部与耳部的分数为同图内相对值，不是校准概率。'
      : '该分数为关键点预测头的输出，用于比较同图内不同点位的把握程度。') + dimNote;
  el.innerHTML = `
    <span class="panel-title">点位说明</span>
    <div class="detail-title"><strong>${esc(meta.name)}</strong><span>${esc(meta.code || p.code)}</span></div>
    <div class="detail-zone">${esc(meta.zone || meta.location || '')}</div>
    <div class="detail-conf">
      <span>置信度</span>
      <b class="detail-conf-pct num">${conf}</b>
      <span class="conf-pill conf-${ck}">${confLevel(p.conf)}</span>
    </div>
    <div class="detail-confbar"><i style="width:${p.conf == null ? 100 : p.conf * 100}%"></i></div>
    <p class="detail-conf-note">${confNote}</p>
    <div class="detail-row"><b>位置</b>${esc(meta.location || '—')}</div>
    <div class="detail-row"><b>取穴</b>${esc(meta.how || '—')}</div>
    <div class="detail-row"><b>${isHand ? '常用主治' : '说明'}</b>${esc(meta.indication || '—')}</div>`;
}

function focusPoint(p) {
  // center the selected point if it is off-screen
  const r = imgRect();
  const x = r.x + p.x * r.w, y = r.y + p.y * r.h;
  if (x < 30 || x > Demo.cw - 30 || y < 30 || y > Demo.ch - 30) {
    Demo.panX += Demo.cw / 2 - x;
    Demo.panY += Demo.ch / 2 - y;
    draw();
  }
}

function openSamplePicker() {
  const html = `
    <div class="modal-head">
      <div><h3>选择测试样张</h3><p>手部、面部、耳部测试集样张，点击即载入并识别。</p></div>
      <div class="seg seg-sm" id="sampleTabs">
        ${['hand', 'face', 'ear'].map((m) => `<button data-modality="${m}" class="${m === Demo.modality ? 'active' : ''}">${DATASET_NAMES[m]}</button>`).join('')}
      </div>
    </div>
    <div class="gallery-grid sample-grid" id="sampleGrid"></div>`;
  openModal(html);
  const renderGrid = (m) => {
    const list = APP.benchmark?.samples?.[m] || [];
    const grid = $('sampleGrid');
    grid.innerHTML = list.map((s, i) => `<button class="gallery-item" data-idx="${i}" style="border:1px solid var(--line);padding:0;background:none">
      <img src="${s.file}" alt="${DATASET_NAMES[m]}样张 ${i + 1}" loading="lazy">
      <span class="gallery-count">${s.points.filter((p) => p.v).length} 点</span>
    </button>`).join('');
    grid.querySelectorAll('[data-idx]').forEach((b) => {
      b.addEventListener('click', () => { closeModal(); loadSample(m, parseInt(b.dataset.idx, 10)); });
    });
  };
  renderGrid(Demo.modality);
  $('sampleTabs').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      $('sampleTabs').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
      renderGrid(b.dataset.modality);
    });
  });
}

/* ---------- camera ---------- */
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) { toast('当前浏览器不支持摄像头', 'error'); return; }
  try {
    Demo.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1600 } }, audio: false });
    const video = $('cameraVideo');
    video.srcObject = Demo.stream;
    await video.play();
    video.hidden = false;
    $('cameraBar').hidden = false;
    $('stageEmpty').hidden = true;
    $('stageView').hidden = true;
  } catch (err) {
    toast('无法访问摄像头：' + (err.message || '权限被拒绝'), 'error');
  }
}

function shootCamera() {
  const video = $('cameraVideo');
  if (!video.videoWidth) return;
  const c = $('cameraCanvas');
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext('2d').drawImage(video, 0, 0);
  const url = c.toDataURL('image/jpeg', 0.92);
  stopCamera();
  const img = new Image();
  img.onload = () => { setImage(img, 'camera.jpg'); predictCurrent(); };
  img.src = url;
}

function stopCamera() {
  Demo.stream?.getTracks().forEach((t) => t.stop());
  Demo.stream = null;
  $('cameraVideo').hidden = true;
  $('cameraVideo').srcObject = null;
  $('cameraBar').hidden = true;
  if (Demo.img) { $('stageView').hidden = false; draw(); }
  else $('stageEmpty').hidden = false;
}

/* ---------- modality ---------- */
function setModality(modality, opts = {}) {
  if (!['hand', 'face', 'ear'].includes(modality)) return;
  const changed = Demo.modality !== modality;
  Demo.modality = modality;
  const defaultThreshold = modality === 'ear' ? 0.10 : modality === 'face' ? 0.5 : 0.2;
  Demo.threshold = defaultThreshold;
  const slider = $('threshold');
  if (slider) { slider.value = String(defaultThreshold); $('thresholdOut').textContent = defaultThreshold.toFixed(2); }
  updateModalityUI();
  if (changed && !opts.silent) {
    if (Demo.img) {
      if (Demo.isSample) loadSample(modality, 0);
      else clearStage();
    }
  }
}

function updateModalityUI() {
  document.querySelectorAll('#demoModality .modality-item').forEach((b) => b.classList.toggle('active', b.dataset.modality === Demo.modality));
  $('modelReadout').innerHTML = `当前部位：<b>${DATASET_NAMES[Demo.modality]}</b>`;
  $('inputHint').textContent = Demo.modality === 'hand'
    ? '建议：手部完整入镜，手背或手心朝上，避免手指遮挡。'
    : Demo.modality === 'face'
      ? '建议：正面人脸，五官完整，避免大幅侧脸与强阴影。'
      : '建议：单侧耳廓完整入镜，正面或轻度侧面，避免头发遮挡。';
  renderResults();
}

function clearStage() {
  Demo.img = null;
  Demo.points = [];
  Demo.selected = null;
  Demo.sample = null;
  Demo.isSample = false;
  Demo.fallback = false;
  $('stageView').hidden = true;
  $('stageEmpty').hidden = false;
  $('stageBadge').hidden = true;
  $('stageFile').textContent = '尚未载入图像';
  $('stageMeta').innerHTML = '<span>预览坐标按原图归一化</span>';
  $('resultTime').textContent = '';
  $('stage').style.height = '';
  $('stage').style.minHeight = '';
  renderResults();
  renderDetail(null);
  resizeScene();
}

/* ---------- export ---------- */
function exportAnnotation() {
  if (!Demo.img) { toast('请先载入图片', 'error'); return; }
  const pts = visiblePoints();
  if (!pts.length) { toast('没有可导出的点位', 'error'); return; }
  const max = 2400;
  const s = Math.min(1, max / Math.max(Demo.img.naturalWidth, Demo.img.naturalHeight));
  const w = Math.round(Demo.img.naturalWidth * s);
  const h = Math.round(Demo.img.naturalHeight * s);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(Demo.img, 0, 0, w, h);

  const R = Math.max(5, Math.min(13, w * 0.008));
  const placed = [];
  pts.forEach((p) => {
    const x = p.x * w, y = p.y * h;
    ctx.beginPath(); ctx.arc(x, y, R * 2.1, 0, Math.PI * 2); ctx.fillStyle = 'rgba(166,56,43,.18)'; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, R, 0, Math.PI * 2); ctx.fillStyle = '#B23A2C'; ctx.fill();
    ctx.lineWidth = Math.max(2, R * .25); ctx.strokeStyle = '#fff'; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, R * .26, 0, Math.PI * 2); ctx.fillStyle = '#fff'; ctx.fill();

    if (!Demo.showLabels) return;
    const meta = pointMeta(Demo.modality, p.code);
    const name = meta && !String(meta.name).includes('点位') ? ' ' + meta.name : '';
    const text = p.code + name;
    const conf = p.conf != null && Demo.showConf ? confPct(p.conf) : '';
    ctx.font = '600 13px "Microsoft YaHei", sans-serif';
    const tw = ctx.measureText(text).width;
    const cw = conf ? ctx.measureText(conf).width + 12 : 0;
    const bw = tw + cw + 18, bh = 25;
    let bx = x + R + 8, by = y - bh / 2;
    if (bx + bw > w) bx = x - R - 8 - bw;
    by = Math.max(2, Math.min(by, h - bh - 2));
    let guard = 0;
    while (placed.some((b) => Math.abs(b.y - by) < bh + 2 && bx < b.x + b.w && bx + bw > b.x) && guard < 12) { by += bh + 3; guard++; }
    placed.push({ x: bx, y: by, w: bw, h: bh });
    ctx.beginPath(); ctx.moveTo(x + R * .8, y); ctx.lineTo(bx > x ? bx : bx + bw, by + bh / 2);
    ctx.strokeStyle = 'rgba(20,18,14,.45)'; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = 'rgba(24,22,18,.88)';
    roundRect(ctx, bx, by, bw, bh, 3); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.textBaseline = 'middle'; ctx.font = '600 13px "Microsoft YaHei", sans-serif';
    ctx.fillText(text, bx + 9, by + bh / 2 + .5);
    if (conf) { ctx.fillStyle = 'rgba(255,255,255,.65)'; ctx.font = '400 11px Bahnschrift, sans-serif'; ctx.fillText(conf, bx + bw - 9, by + bh / 2 + .5); }
  });
  ctx.textBaseline = 'alphabetic';

  // footer strip
  const fs = Math.round(w * 0.016);
  ctx.fillStyle = 'rgba(24,22,18,.72)';
  ctx.fillRect(0, h - fs * 2.4, w, fs * 2.4);
  ctx.fillStyle = '#F7F2E7';
  ctx.font = `500 ${fs}px "Microsoft YaHei", sans-serif`;
  ctx.fillText(`穴位视觉 · ${DATASET_NAMES[Demo.modality]} · ${modelMeta(DEPLOY[Demo.modality].id).name}`, fs, h - fs * .85);
  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(247,242,231,.65)';
  ctx.font = `400 ${fs * .8}px Bahnschrift, sans-serif`;
  ctx.fillText('仅供教学与辅助参考', w - fs, h - fs * .85);
  ctx.textAlign = 'left';

  c.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${Demo.imgName.replace(/\.[^.]+$/, '')}_acupoints.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    toast('标注图已导出');
  }, 'image/png');
}
