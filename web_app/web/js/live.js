/* Real-time camera workbench: multi-modality inference + temporal tracking. */
const Live = {
  modality: 'hand',
  stream: null,
  video: null,
  canvas: null,
  ctx: null,
  ws: null,
  running: false,
  busy: false,
  intentionalClose: false,
  tracks: { hand: new Map(), face: new Map(), ear: new Map() },
  counts: { hand: 0, face: 0, ear: 0 },
  scores: { hand: null, face: null, ear: null },
  cw: 0,
  ch: 0,
  dpr: 1,
  rect: null,
  sentAt: 0,
  ms: 0,
  inferMs: 0,
  fps: 0,
  recvCount: 0,
  fpsT0: 0,
  lastSend: 0,
  pumpId: 0,
  capCanvas: null,
  init: false,
  facing: 'environment',
  net: null,
  lastError: 0,
  zoom: 1,
};

const LIVE_META = {
  hand: { label: '手部', color: '#B23A2C', scoreGate: 0.03, pointGate: 0.12 },
  face: { label: '面部', color: '#2F6B54', scoreGate: 0.10, pointGate: 0.30 },
  ear:  { label: '耳部', color: '#AD8239', scoreGate: 0.03, pointGate: 0.25 },
};
const LIVE_ORDER = ['hand', 'face', 'ear'];
const HOLD_MS = 1300;
const REMOVE_MS = 2600;
const ZOOM_STEPS = [1, 2, 3];

function liveEl(id) { return document.getElementById(id); }
function liveSleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function initLive() {
  if (Live.init) return;
  Live.init = true;
  Live.video = liveEl('liveVideo');
  Live.canvas = liveEl('liveCanvas');
  Live.ctx = Live.canvas.getContext('2d');
  const stage = liveEl('liveStage');
  const ro = new ResizeObserver(() => resizeLive());
  ro.observe(stage);
  resizeLive();

  document.querySelectorAll('#liveModality button').forEach((b) => {
    b.addEventListener('click', () => setLiveModality(b.dataset.modality));
  });
  ['liveStart', 'liveStart2'].forEach((id) => liveEl(id)?.addEventListener('click', startLive));
  liveEl('liveStop')?.addEventListener('click', stopLive);
  liveEl('liveFlip')?.addEventListener('click', flipLiveCamera);
  liveEl('liveZoom')?.addEventListener('click', cycleLiveZoom);
  window.addEventListener('resize', resizeLive);
  updateLiveModelUI();
  updateLiveZoomUI();
}

function enterLive() {
  initLive();
  const auto = new URLSearchParams(location.search).get('autostart') === '1';
  if (auto && !Live.running) setTimeout(() => startLive(), 500);
}

function leaveLive() {
  if (Live.running) stopLive();
}

function resizeLive() {
  if (!Live.canvas) return;
  const stage = liveEl('liveStage');
  if (!stage) return;
  const r = stage.getBoundingClientRect();
  Live.cw = Math.max(1, r.width);
  Live.ch = Math.max(1, r.height);
  Live.dpr = Math.min(window.devicePixelRatio || 1, 2);
  Live.canvas.width = Math.round(Live.cw * Live.dpr);
  Live.canvas.height = Math.round(Live.ch * Live.dpr);
  Live.canvas.style.width = Live.cw + 'px';
  Live.canvas.style.height = Live.ch + 'px';
  drawLive();
}

function setLiveStatus(text, bad = false) {
  const el = liveEl('liveStatus');
  if (!el) return;
  el.textContent = text;
  el.classList.toggle('bad', bad);
}

function liveToast(msg) {
  const now = performance.now();
  if (now - Live.lastError < 3000) return;
  Live.lastError = now;
  toast(msg, 'error');
}

const LIVE_GUIDE = {
  hand: ['手背或手心完整入镜，五指分开', '手背显示 TE3/LI4/LI5，手心显示 LU10/HT7；被遮挡的点不会显示。'],
  face: ['正脸、五官完整，避免逆光', '面部 12 个点位，按数据集编号显示。'],
  ear: ['单侧耳廓完整，拨开头发', '耳部 13 个点位，按数据集编号显示。'],
};

function updateLiveModelUI() {
  const guide = LIVE_GUIDE[Live.modality] || LIVE_GUIDE.hand;
  const title = liveEl('liveGuideTitle');
  const note = liveEl('liveGuideNote');
  if (title) title.textContent = guide[0];
  if (note) note.textContent = guide[1];
  document.querySelectorAll('#liveModality button').forEach((b) => b.classList.toggle('active', b.dataset.modality === Live.modality));
}

function setLiveModality(m) {
  if (!['hand', 'face', 'ear'].includes(m) || m === Live.modality) return;
  Live.modality = m;
  clearTracks();
  updateLiveModelUI();
  drawLive();
  if (Live.running) {
    setLiveStatus('切换模型…');
    connectLiveWs();
  }
}

function clearTracks() {
  LIVE_ORDER.forEach((m) => {
    Live.tracks[m].clear();
    Live.counts[m] = 0;
    Live.scores[m] = null;
  });
}

async function startLive() {
  if (Live.running) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    liveToast('无法调用摄像头，请检查浏览器权限后重试');
    setLiveStatus('摄像头不可用', true);
    return;
  }
  setLiveStatus('请求摄像头权限…');
  try {
    Live.stream = await getUserMediaFacing(Live.facing);
  } catch (err) {
    console.warn('[camera]', err);
    setLiveStatus('摄像头未授权或被占用：' + (err.message || err.name), true);
    toast('无法打开摄像头：' + (err.message || err.name), 'error');
    return;
  }
  Live.video.srcObject = Live.stream;
  try { await Live.video.play(); } catch (e) { /* autoplay with gesture */ }
  await new Promise((resolve) => {
    if (Live.video.videoWidth) return resolve();
    Live.video.onloadedmetadata = () => resolve();
    setTimeout(resolve, 2500);
  });
  const vw = Live.video.videoWidth, vh = Live.video.videoHeight;
  if (vw && vh) liveEl('liveStage').style.aspectRatio = `${vw} / ${vh}`;
  Live.running = true;
  clearTracks();
  Live.recvCount = 0;
  Live.fpsT0 = performance.now();
  Live.fps = 0;
  liveEl('livePlaceholder').hidden = true;
  liveEl('liveHud').hidden = false;
  liveEl('liveBadge').hidden = false;
  liveEl('liveScan').hidden = false;
  liveEl('liveStart').hidden = true;
  liveEl('liveStart2').hidden = true;
  liveEl('liveFlip').hidden = false;
  liveEl('liveStop').hidden = false;
  liveEl('liveZoom').hidden = false;
  resizeLive();
  updateLiveModelUI();
  updateLiveHud();
  connectLiveWs();
  const id = ++Live.pumpId;
  livePump(id);
  setLiveStatus('摄像头已开启 · 连接推理服务…');
}

function getUserMediaFacing(facing) {
  const base = { audio: false };
  return navigator.mediaDevices.getUserMedia({
    ...base,
    video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
  }).catch(() => navigator.mediaDevices.getUserMedia({ ...base, video: true }));
}

async function flipLiveCamera() {
  if (!Live.running) return;
  Live.facing = Live.facing === 'environment' ? 'user' : 'environment';
  try {
    const next = await getUserMediaFacing(Live.facing);
    const old = Live.stream;
    Live.stream = next;
    Live.video.srcObject = next;
    try { await Live.video.play(); } catch (e) { /* ignore */ }
    old?.getTracks().forEach((t) => t.stop());
    await new Promise((resolve) => setTimeout(resolve, 250));
    const vw = Live.video.videoWidth, vh = Live.video.videoHeight;
    if (vw && vh) liveEl('liveStage').style.aspectRatio = `${vw} / ${vh}`;
    resizeLive();
    setLiveStatus(Live.facing === 'user' ? '已切到前置摄像头' : '已切到后置摄像头');
  } catch (err) {
    Live.facing = Live.facing === 'environment' ? 'user' : 'environment';
    toast('切换摄像头失败：' + (err.message || err.name), 'error');
  }
}

function cycleLiveZoom() {
  const i = ZOOM_STEPS.indexOf(Live.zoom);
  Live.zoom = ZOOM_STEPS[(i + 1) % ZOOM_STEPS.length];
  updateLiveZoomUI();
  if (Live.running) {
    drawLive();
    setLiveStatus(Live.zoom === 1 ? '取消放大 · 全画面推理' : `放大 ${Live.zoom}× · 只推理画面中心`);
  }
}

function updateLiveZoomUI() {
  const b = liveEl('liveZoom');
  if (!b) return;
  b.textContent = Live.zoom === 1 ? '放大 1×' : `放大 ${Live.zoom}×`;
  b.classList.toggle('active', Live.zoom > 1);
}

function stopLive() {
  Live.running = false;
  Live.pumpId++;
  Live.intentionalClose = true;
  if (Live.ws) {
    try { Live.ws.close(); } catch (e) { /* ignore */ }
    Live.ws = null;
  }
  Live.stream?.getTracks().forEach((t) => t.stop());
  Live.stream = null;
  Live.video.srcObject = null;
  clearTracks();
  Live.busy = false;
  Live.ms = 0;
  Live.fps = 0;
  const ctx = Live.ctx;
  if (ctx) { ctx.setTransform(Live.dpr, 0, 0, Live.dpr, 0, 0); ctx.clearRect(0, 0, Live.cw, Live.ch); }
  liveEl('livePlaceholder').hidden = false;
  liveEl('liveHud').hidden = true;
  liveEl('liveBadge').hidden = true;
  liveEl('liveScan').hidden = true;
  liveEl('liveStart').hidden = false;
  liveEl('liveStart2').hidden = false;
  liveEl('liveFlip').hidden = true;
  liveEl('liveStop').hidden = true;
  liveEl('liveZoom').hidden = true;
  liveEl('liveStage').style.aspectRatio = '16 / 9';
  setLiveStatus('摄像头未开启');
  resizeLive();
}

function connectLiveWs() {
  if (Live.ws) {
    Live.ws.onclose = null;
    Live.ws.onmessage = null;
    Live.ws.onerror = null;
    try { Live.ws.close(); } catch (e) { /* ignore */ }
    Live.ws = null;
  }
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/predict?modality=${encodeURIComponent(Live.modality)}`);
  Live.ws = ws;
  Live.busy = false;
  ws.onopen = () => {
    if (!Live.running) return;
    setLiveStatus(`已连接 · ${LIVE_META[Live.modality].label}实时推理中`);
  };
  ws.onmessage = (ev) => {
    let j;
    try { j = JSON.parse(ev.data); } catch (e) { return; }
    if (j.error) {
      setLiveStatus(j.error, true);
      liveToast(j.error);
      Live.busy = false;
      return;
    }
    const now = performance.now();
    if (j.results) {
      const rs = j.results;
      // 单帧漏检时不要把分数清成 0：画面里还留着点位，显示 0.00 会自相矛盾
      LIVE_ORDER.forEach((m) => {
        const s = rs[m]?.score;
        if (s != null && s > 0) Live.scores[m] = s;
        ingestGroup(m, rs[m], now);
      });
    } else {
      const m = j.modality || Live.modality;
      if (j.score != null && j.score > 0) Live.scores[m] = j.score;
      ingestGroup(m, j, now);
    }
    Live.inferMs = j.latency_ms || 0;
    if (Live.sentAt) Live.ms = performance.now() - Live.sentAt;
    Live.recvCount++;
    Live.busy = false;
    drawLive();
    updateLiveHud();
  };
  ws.onclose = (ev) => {
    Live.busy = false;
    if (ev && ev.code === 4401) {
      // 未登录或登录已过期：停摄像头、复位界面，回登录页
      Live.intentionalClose = true;
      stopLive();
      setLiveStatus('登录已过期，请重新登录', true);
      if (typeof Auth !== 'undefined') Auth.toLogin();
      return;
    }
    if (Live.running && !Live.intentionalClose) {
      setLiveStatus('连接断开，1 秒后重连…', true);
      setTimeout(() => { if (Live.running) connectLiveWs(); }, 1000);
    }
  };
  ws.onerror = () => { /* close handles */ };
}

function ingestGroup(modality, res, now) {
  if (!res || res.error || !Array.isArray(res.points)) return;
  const meta = LIVE_META[modality];
  if (!meta) return;
  const score = res.score == null ? 0 : res.score;
  if (score < meta.scoreGate) return;
  const map = Live.tracks[modality];
  res.points.forEach((p) => {
    const conf = p.conf == null ? 1 : p.conf;
    if (conf < meta.pointGate) return;
    const tr = map.get(p.code);
    if (!tr) {
      map.set(p.code, { code: p.code, x: p.x, y: p.y, t: now, lastSeen: now, conf });
      return;
    }
    // 纯位置低通，不做速度外推：外推遇到单帧抖动会把点甩到画面外（"跑偏"的主因）。
    // 偏差过大时降权，避免两个目标/误检之间来回跳。
    const dist = Math.hypot(p.x - tr.x, p.y - tr.y);
    let a = 0.35 + 0.45 * Math.min(1, conf);
    if (dist > 0.18) a = Math.min(a, 0.16);
    tr.x += a * (p.x - tr.x);
    tr.y += a * (p.y - tr.y);
    tr.t = now; tr.lastSeen = now; tr.conf = conf;
  });
}

function visibleTracks(modality, now) {
  const map = Live.tracks[modality];
  const out = [];
  map.forEach((tr) => {
    const age = now - tr.lastSeen;
    if (age > REMOVE_MS) { map.delete(tr.code); return; }
    if (age > HOLD_MS) return;
    const x = Math.max(0, Math.min(1, tr.x));
    const y = Math.max(0, Math.min(1, tr.y));
    const fadeStart = HOLD_MS * 0.45;
    const opacity = age < fadeStart ? 1 : Math.max(0.16, 1 - (age - fadeStart) / (HOLD_MS - fadeStart));
    out.push({ code: tr.code, x, y, conf: tr.conf, opacity, age });
  });
  return out;
}

async function captureLiveFrame() {
  const vw = Live.video.videoWidth, vh = Live.video.videoHeight;
  if (!vw || !vh) return null;
  if (!Live.capCanvas) Live.capCanvas = document.createElement('canvas');
  const c = Live.capCanvas;
  const view = liveSourceRect(vw, vh);
  const max = 640;
  const s = Math.min(1, max / Math.max(view.w, view.h));
  const w = Math.max(2, Math.round(view.w * s)), h = Math.max(2, Math.round(view.h * s));
  if (c.width !== w) c.width = w;
  if (c.height !== h) c.height = h;
  const ctx = c.getContext('2d');
  ctx.drawImage(Live.video, view.x, view.y, view.w, view.h, 0, 0, w, h);
  return new Promise((resolve) => c.toBlob(resolve, 'image/jpeg', 0.7));
}

/* 当前变焦下真正送进模型的视频区域（源像素坐标，居中裁切）。 */
function liveSourceRect(vw, vh) {
  const z = Math.max(1, Live.zoom || 1);
  const w = vw / z, h = vh / z;
  return { x: (vw - w) / 2, y: (vh - h) / 2, w, h };
}

async function livePump(id) {
  while (Live.running && Live.pumpId === id) {
    const now = performance.now();
    drawLive();
    if (Live.ws && Live.ws.readyState === 1 && !Live.busy && now - Live.lastSend > 55) {
      const blob = await captureLiveFrame();
      if (blob && Live.ws?.readyState === 1 && Live.running && Live.pumpId === id) {
        Live.busy = true;
        Live.lastSend = performance.now();
        Live.sentAt = Live.lastSend;
        const buf = await blob.arrayBuffer();
        try { Live.ws.send(buf); } catch (e) { Live.busy = false; }
      }
    }
    updateLiveHud();
    await liveSleep(40);
  }
}

function updateLiveHud() {
  const now = performance.now();
  if (now - Live.fpsT0 >= 1000) {
    Live.fps = (Live.recvCount * 1000) / (now - Live.fpsT0);
    Live.recvCount = 0;
    Live.fpsT0 = now;
  }
  const counts = { hand: 0, face: 0, ear: 0 };
  LIVE_ORDER.forEach((m) => { counts[m] = visibleTracks(m, now).length; });
  Live.counts = counts;
  const total = counts.hand + counts.face + counts.ear;
  const fps = liveEl('liveFps');
  if (fps) fps.textContent = Live.fps ? Live.fps.toFixed(1) : '0.0';
  const ms = liveEl('liveMs');
  if (ms) ms.textContent = Live.ms ? Math.round(Live.ms) : '—';
  const n = liveEl('liveN');
  if (n) n.textContent = String(total);
  const confEl = liveEl('liveConf');
  if (confEl) {
    let sum = 0, num = 0;
    LIVE_ORDER.forEach((m) => {
      visibleTracks(m, now).forEach((p) => {
        if (p.conf != null) { sum += p.conf; num++; }
      });
    });
    confEl.textContent = num ? (sum / num).toFixed(2) : '—';
  }
}

function drawLive() {
  const ctx = Live.ctx;
  if (!ctx || !Live.canvas) return;
  ctx.setTransform(Live.dpr, 0, 0, Live.dpr, 0, 0);
  ctx.clearRect(0, 0, Live.cw, Live.ch);
  ctx.fillStyle = '#1B1A17';
  ctx.fillRect(0, 0, Live.cw, Live.ch);
  const vw = Live.video?.videoWidth, vh = Live.video?.videoHeight;
  if (!vw || !vh) return;
  const view = liveSourceRect(vw, vh);
  const s = Math.min(Live.cw / vw, Live.ch / vh);
  const w = vw * s, h = vh * s;
  const x = (Live.cw - w) / 2, y = (Live.ch - h) / 2;
  Live.rect = { x, y, w, h };
  // 与 captureLiveFrame 用同一块裁切区域，归一化坐标才能一一对上
  ctx.drawImage(Live.video, view.x, view.y, view.w, view.h, x, y, w, h);
  ctx.strokeStyle = 'rgba(247,242,231,.12)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + .5, y + .5, w - 1, h - 1);

  const now = performance.now();
  const modalities = [Live.modality];
  const R = Math.max(5, Math.min(10, w * 0.009));

  modalities.forEach((m) => {
    const pts = visibleTracks(m, now);
    if (!pts.length) return;
    const meta = LIVE_META[m];
    pts.forEach((p) => {
      const px = x + p.x * w, py = y + p.y * h;
      ctx.save();
      ctx.globalAlpha = p.opacity;
      ctx.beginPath(); ctx.arc(px, py, R * 2, 0, Math.PI * 2);
      ctx.fillStyle = hexA(meta.color, 0.18); ctx.fill();
      ctx.beginPath(); ctx.arc(px, py, R, 0, Math.PI * 2);
      ctx.fillStyle = meta.color; ctx.fill();
      ctx.lineWidth = Math.max(1.5, R * .25); ctx.strokeStyle = '#FFFDF7'; ctx.stroke();
      ctx.beginPath(); ctx.arc(px, py, R * .26, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFDF7'; ctx.fill();
      ctx.restore();
    });

    if (!pts.length) return;
    const labelOf = (p) => {
      const meta = pointMeta(m, p.code);
      if (meta && !String(meta.name).includes('点位')) return `${p.code} ${meta.name}`;
      return p.code;
    };
    ctx.font = '600 10px "Microsoft YaHei", system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    // 点位密集（目标在画面里较小时）改用右侧列队标签，避免标签互相压住
    const ysSorted = pts.map((p) => y + p.y * h).sort((a, b) => a - b);
    let crowded = pts.length > 6;
    for (let i = 1; i < ysSorted.length && !crowded; i++) {
      if (ysSorted[i] - ysSorted[i - 1] < 21) crowded = true;
    }
    if (crowded) {
      const items = pts.slice().sort((a, b) => a.y - b.y);
      const texts = items.map((p) => `${labelOf(p)} ${confPct(p.conf)}`);
      const tw = Math.max(...texts.map((t) => ctx.measureText(t).width));
      const bw = tw + 14, bh = 18;
      const colX = x + w - bw - 16;
      const step = Math.min(20, (h - 16) / items.length);
      const startY = Math.max(y + 6, Math.min(y + h - step * items.length - 6, items[0].y * h + y - step));
      items.forEach((p, i) => {
        const px = x + p.x * w, py = y + p.y * h;
        const by = startY + i * step;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(colX, by + bh / 2);
        ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 0.8; ctx.stroke();
        ctx.fillStyle = 'rgba(28,26,22,.82)';
        roundRect(ctx, colX, by, bw, bh, 2); ctx.fill();
        ctx.fillStyle = '#F9F5EA';
        ctx.fillText(texts[i], colX + 7, by + bh / 2 + .5);
      });
    } else {
      pts.forEach((p) => {
        const px = x + p.x * w, py = y + p.y * h;
        const text = `${labelOf(p)} ${confPct(p.conf)}`;
        const tw = ctx.measureText(text).width;
        let bx = px + 14, by = py - 9;
        if (bx + tw + 14 > x + w) bx = px - tw - 28;
        by = Math.max(y + 2, Math.min(by, y + h - 20));
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(bx, by + 9);
        ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 0.8; ctx.stroke();
        ctx.fillStyle = 'rgba(28,26,22,.82)';
        roundRect(ctx, bx, by, tw + 14, 18, 2); ctx.fill();
        ctx.fillStyle = '#F9F5EA';
        ctx.fillText(text, bx + 7, by + 9.5);
      });
    }
  });
  ctx.textBaseline = 'alphabetic';
}

function hexA(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  return `rgba(${r},${g},${b},${alpha})`;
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
