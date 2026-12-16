/* Router, home, user guide, admin console, shared UI. */
const AREAS = {
  home: { label: '首页', items: [] },
  user: {
    label: '用户端', items: [
      { page: 'user-demo', href: '#/user/demo', label: '图片识别' },
      { page: 'user-live', href: '#/user/live', label: '实时识别' },
      { page: 'user-guide', href: '#/user/guide', label: '穴位说明' },
      { page: 'user-tech', href: '#/user/tech', label: '技术信息' },
    ],
  },
  admin: {
    label: '管理平台', items: [
      { page: 'admin-overview', href: '#/admin/overview', label: '概览' },
      { page: 'admin-lab', href: '#/admin/lab', label: '基准评测' },
      { page: 'admin-data', href: '#/admin/data', label: '数据集' },
      { page: 'admin-method', href: '#/admin/method', label: '方法' },
      { page: 'admin-system', href: '#/admin/system', label: '系统' },
    ],
  },
};
const ROUTE_MAP = {
  'home': { page: 'home', area: 'home' },
  'user/demo': { page: 'user-demo', area: 'user' },
  'user/live': { page: 'user-live', area: 'user' },
  'user/guide': { page: 'user-guide', area: 'user' },
  'user/tech': { page: 'user-tech', area: 'user' },
  'admin/overview': { page: 'admin-overview', area: 'admin' },
  'admin/lab': { page: 'admin-lab', area: 'admin' },
  'admin/data': { page: 'admin-data', area: 'admin' },
  'admin/method': { page: 'admin-method', area: 'admin' },
  'admin/system': { page: 'admin-system', area: 'admin' },
  'login': { page: 'login', area: null },
  'account': { page: 'account', area: null },
};
const LEGACY_ROUTES = { demo: 'user/demo', live: 'user/live', lab: 'admin/lab', data: 'admin/data', method: 'admin/method', about: 'admin/system' };
const SERVICE_META = [
  { key: 'hand', label: '手部', model: 'YOLO11-pose', file: 'hand_yolo11n.pt', points: 5, self: 0.665 },
  { key: 'face', label: '面部', model: 'Keypoint R-CNN', file: 'face_keypointrcnn.pt', points: 12, self: 0.857 },
  { key: 'ear', label: '耳部', model: 'ViTPose-S', file: 'ear_vitpose_s.pt', points: 13, self: 0.865 },
];
const Lab = { dataset: 'hand', split: 'grouped', metric: 'pck05', sort: { key: 'pck05', dir: -1 }, heatModel: null };
const Gallery = { dataset: 'hand' };
const Hero = { modality: 'hand', index: 0 };
const Guide = { modality: 'hand' };

function toast(msg, kind = '') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast show ' + (kind === 'error' ? 'error' : '');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.className = 'toast ' + (kind === 'error' ? 'error' : ''); }, 3600);
}

function openModal(html) {
  document.getElementById('modalBody').innerHTML = html;
  const m = document.getElementById('modelModal');
  m.hidden = false;
  document.body.classList.add('locked');
}
function closeModal() {
  document.getElementById('modelModal').hidden = true;
  document.body.classList.remove('locked');
}

/* ---------------- router ---------------- */
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, '');
  const parts = raw.split('/').filter(Boolean);
  let key = parts[0] || 'home';
  let arg = '';

  if (key === 'user') {
    const sub = parts[1] || 'demo';
    if (['hand', 'face', 'ear'].includes(sub)) {
      key = 'user/demo';
      arg = sub;
    } else if (['demo', 'live', 'guide', 'tech'].includes(sub)) {
      key = `user/${sub}`;
      arg = parts[2] || '';
    } else {
      key = 'user/demo';
    }
  } else if (key === 'admin') {
    const sub = parts[1] || 'overview';
    key = ['overview', 'lab', 'data', 'method', 'system'].includes(sub) ? `admin/${sub}` : 'admin/overview';
  } else if (LEGACY_ROUTES[key]) {
    arg = parts[1] || '';
    key = LEGACY_ROUTES[key];
  } else if (!['home', 'login', 'account'].includes(key)) {
    key = 'home';
  }

  const route = ROUTE_MAP[key] || ROUTE_MAP.home;
  return { ...route, key, arg };
}

function renderSubNav(area, page) {
  const nav = document.getElementById('subNav');
  const inner = document.getElementById('subNavInner');
  if (!nav || !inner) return;
  const conf = AREAS[area];
  if (!conf || !conf.items.length) {
    nav.hidden = true;
    inner.innerHTML = '';
    return;
  }
  nav.hidden = false;
  inner.innerHTML = `<span class="sub-nav-area">${esc(conf.label)}</span>` +
    conf.items.map((it) => `<a href="${it.href}" class="${it.page === page ? 'active' : ''}">${esc(it.label)}</a>`).join('');
}

function route() {
  if (typeof Auth !== 'undefined' && !Auth.ready) return;
  const { page, area, arg } = parseHash();

  // 登录门禁：首页公开；用户端 / 账户需登录；管理平台需管理员
  if (page === 'login' && Auth.user) {
    location.hash = Auth.homeFor();
    return;
  }
  const needsLogin = page.startsWith('user-') || page.startsWith('admin-') || page === 'account';
  if (needsLogin && !Auth.user) {
    Auth.toLogin();
    return;
  }
  if (page.startsWith('admin-') && !Auth.isAdmin()) {
    toast('管理平台需要管理员账号', 'error');
    location.hash = Auth.homeFor();
    return;
  }

  document.querySelectorAll('.page').forEach((sec) => sec.classList.toggle('active', sec.dataset.page === page));
  document.querySelectorAll('#mainNav a').forEach((a) => a.classList.toggle('active', a.dataset.area === area));
  renderSubNav(area, page);
  document.getElementById('mainNav').classList.remove('open');
  document.getElementById('navToggle').setAttribute('aria-expanded', 'false');
  window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });

  if (page === 'user-demo') {
    initDemo();
    if (['hand', 'face', 'ear'].includes(arg) && arg !== Demo.modality) {
      setModality(arg, { silent: true });
      loadSample(arg, 0);
    } else {
      requestAnimationFrame(() => {
        resizeScene();
        if (!Demo.img && APP.benchmark) loadSample(Demo.modality, 0);
      });
    }
  }
  if (page === 'user-live') enterLive();
  else if (typeof Live !== 'undefined' && Live.running) leaveLive();
  if (page === 'admin-lab') renderLab();
  if (page === 'admin-data') renderData();
  if (page === 'admin-overview') renderAdminOverview();
  if (page === 'user-guide') {
    if (['hand', 'face', 'ear'].includes(arg)) Guide.modality = arg;
    renderGuide();
  }
  if (page === 'home') renderHero();
  if (page === 'admin-system') renderSystemInfo();
  if (page === 'login') renderLogin();
  if (page === 'account') renderAccount();
  revealPage(page);
}

function revealPage(page) {
  const sec = document.querySelector(`.page[data-page="${page}"]`);
  if (!sec) return;
  requestAnimationFrame(() => {
    sec.querySelectorAll('.reveal').forEach((el, i) => setTimeout(() => el.classList.add('in'), Math.min(i * 40, 240)));
  });
}

/* ---------------- home ---------------- */
function renderHome() {
  renderHero();
  renderModalityCards();
}

function heroList() { return APP.benchmark?.samples?.[Hero.modality] || []; }

let heroRenderToken = 0;

function renderHero() {
  if (!APP.benchmark) return;
  const list = heroList();
  if (!list.length) return;
  const sample = list[Hero.index % list.length];
  const img = document.getElementById('heroImage');
  const stage = document.getElementById('heroStage');
  const overlay = document.getElementById('heroOverlay');
  if (!img) return;
  const src = sample.file;
  const token = ++heroRenderToken;
  const apply = () => {
    if (token !== heroRenderToken) return;
    stage.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
    const pts = sample.points.filter((p) => p.v);
    const vbH = 1000 * (img.naturalHeight / img.naturalWidth);
    const showLabel = Hero.modality === 'hand';
    const dots = pts.map((p, i) => `<circle cx="${p.x * 1000}" cy="${p.y * vbH}" r="${showLabel ? 8 : 14}" fill="#B23A2C" stroke="#fff" stroke-width="${showLabel ? 3 : 5}" style="animation:pop .5s ${i * 90 + 200}ms both;transform-origin:center"/>`).join('');
    let labels = '';
    if (showLabel) {
      const placed = [];
      const items = pts.map((p) => {
        const meta = pointMeta(Hero.modality, p.name);
        const text = meta && !String(meta.name).includes('点位') ? p.name + ' ' + meta.name : p.name.toUpperCase();
        return { x: p.x * 1000, y: p.y * vbH, text, w: text.length * 12.5 + 12 };
      }).sort((a, b) => a.y - b.y);
      items.forEach((it) => {
        let tx = it.x + 16;
        let ty = it.y - 10;
        if (tx + it.w > 992) tx = it.x - it.w - 16;
        ty = Math.max(4, Math.min(ty, vbH - 26));
        let guard = 0;
        while (placed.some((r) => Math.abs(r.y - ty) < 24) && guard < 12) { ty += 24; guard++; }
        placed.push({ x: tx, y: ty, w: it.w });
        labels += `<g style="animation:fadeIn .4s ${guard * 20 + 260}ms both">
          <line x1="${it.x + 6}" y1="${it.y}" x2="${tx > it.x ? tx : tx + it.w}" y2="${ty + 11}" stroke="rgba(20,18,14,.5)" stroke-width="1.2"/>
          <rect x="${tx}" y="${ty}" width="${it.w}" height="22" rx="2" fill="rgba(24,22,18,.82)"/>
          <text x="${tx + 6}" y="${ty + 15}" fill="#F8F4EA" font-size="18" font-family="Bahnschrift, Microsoft YaHei, sans-serif">${esc(it.text)}</text>
        </g>`;
      });
    }
    overlay.innerHTML = dots + labels;
    overlay.setAttribute('viewBox', `0 0 1000 ${vbH}`);
    overlay.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  };
  if (img.getAttribute('src') !== src) {
    img.onload = apply;
    img.src = src;
  } else if (img.complete && img.naturalWidth) {
    apply();
  } else {
    img.onload = apply;
  }
  document.getElementById('heroIndex').textContent = `${String(Hero.index + 1).padStart(3, '0')} / ${String(list.length).padStart(3, '0')}`;
  document.getElementById('heroPoints').textContent = String(APP.benchmark.dataset_meta[Hero.modality].points);
  document.querySelectorAll('#heroTabs button').forEach((b) => b.classList.toggle('active', b.dataset.modality === Hero.modality));
}

function renderModalityCards() {
  const el = document.getElementById('modalityGrid');
  if (!el || !APP.benchmark) return;
  const COPY = {
    hand: { short: '手背与手心，5 个穴位', body: '手背显示 TE3/LI4/LI5，手心显示 LU10/HT7。' },
    face: { short: '面部 12 个点位', body: '正脸、五官完整，避免逆光。' },
    ear: { short: '耳部 13 个点位', body: '单侧耳廓完整，拨开头发。' },
  };
  el.innerHTML = ['hand', 'face', 'ear'].map((ds) => {
    const meta = APP.benchmark.dataset_meta[ds];
    const sample = APP.benchmark.samples[ds]?.[0];
    const copy = COPY[ds];
    return `<article class="mod-card reveal">
      <a href="#/user/demo/${ds}" aria-label="${DATASET_NAMES[ds]}识别">
        <div class="mod-media">
          ${sample ? `<img src="${sample.file}" alt="${DATASET_NAMES[ds]}样张">` : ''}
          <span class="mod-badge">${meta.points} POINTS</span>
          <span class="mod-shade"></span>
          <div class="mod-caption"><strong>${DATASET_NAMES[ds]}</strong><span>${copy.short}</span></div>
        </div>
      </a>
      <div class="mod-body">
        <p>${copy.body}</p>
        <a class="mod-link" href="#/user/demo/${ds}">用这个部位识别 <span>→</span></a>
      </div>
    </article>`;
  }).join('');
  observeReveals(el);
}

function renderDeployCards() {
  const el = document.getElementById('deployGrid');
  if (!el || !APP.benchmark) return;
  el.innerHTML = ['hand', 'face', 'ear'].map((ds) => {
    const dep = DEPLOY[ds];
    const meta = modelMeta(dep.id);
    const r = result(ds, 'grouped', dep.id);
    const det = APP.benchmark.detection.find((d) => d.dataset === ds && d.model === dep.id);
    const strict = result(ds, 'strict', dep.id);
    return `<article class="deploy-card">
      <div class="dc-top">
        <div><span class="dc-region">${DATASET_NAMES[ds]}</span><div class="dc-name">${esc(meta.name)}</div></div>
        <span class="dc-tag">${isDetection(dep.id) ? '检测范式' : '关键点'}</span>
      </div>
      <div class="dc-metric"><b>${fmt(r?.pck05?.mean)}</b><span>PCK@0.05 · 帧组划分</span></div>
      <p class="dc-note">${esc(dep.why)}</p>
      <div class="dc-stats">
        <span>NME<b>${fmt(r?.nme?.mean)}</b></span>
        <span>参数量<b>${fmtParams(meta.params_M)}</b></span>
        <span>${det ? '定位率' : '严格口径'}<b>${det ? det.det_rate.toFixed(3) : fmt(strict?.pck05?.mean, 3)}</b></span>
      </div>
      <div class="dc-bar"><i style="width:${Math.max(2, (r?.pck05?.mean || 0) * 100)}%"></i></div>
    </article>`;
  }).join('');
}

function renderBenchPreview() {
  const el = document.getElementById('benchPreview');
  if (!el || !APP.benchmark) return;
  el.innerHTML = ['hand', 'face', 'ear'].map((ds) => {
    const models = sortedModels(ds, 'grouped', 'pck05').slice(0, 5);
    const rows = models.map((id) => {
      const r = result(ds, 'grouped', id);
      return { name: modelDisplay(id), value: r?.pck05?.mean || 0 };
    });
    return `<article class="bench-mini reveal">
      <div class="bm-head"><strong>${DATASET_NAMES[ds]}</strong><span>PCK@0.05 · TOP 5</span></div>
      <div id="mini-${ds}"></div>
    </article>`;
  }).join('');
  ['hand', 'face', 'ear'].forEach((ds) => {
    const models = sortedModels(ds, 'grouped', 'pck05').slice(0, 5);
    miniBars(document.getElementById(`mini-${ds}`), models.map((id) => ({ name: modelDisplay(id), value: result(ds, 'grouped', id)?.pck05?.mean || 0 })), { max: 1 });
  });
  observeReveals(el);
}

/* ---------------- admin overview ---------------- */
function renderAdminOverview() {
  renderServiceGrid();
  if (!APP.benchmark) return;
  renderDeployCards();
  renderBenchPreview();
  renderAdminDatasets();
}

function renderServiceGrid() {
  const el = document.getElementById('serviceGrid');
  if (!el) return;
  const engine = APP.engine || {};
  const models = engine.models || {};
  const device = engine.device || '—';
  el.innerHTML = SERVICE_META.map((s) => {
    const st = models[s.key] || {};
    const ready = !!st.ready;
    const ok = !!engine.ok && ready;
    const state = engine.ok ? (ready ? '已就绪' : '未加载') : '服务未连接';
    const meta = APP.benchmark ? modelMeta(DEPLOY[s.key].id) : null;
    const latency = meta?.latency_ms;
    const err = st.error ? `<p class="svc-error">${esc(st.error)}</p>` : '';
    return `<article class="svc-card ${ok ? 'ok' : 'bad'}">
      <div class="svc-top"><span class="svc-region">${s.label}</span><span class="svc-state"><i></i>${state}</span></div>
      <h3>${esc(s.model)}</h3>
      <div class="svc-meta"><span>权重 <b>${esc(s.file)}</b></span><span>点位 <b>${s.points}</b></span><span>设备 <b>${esc(device)}</b></span></div>
      <div class="svc-metrics">
        <div><b class="num">${s.self.toFixed(3)}</b><small>本机复训自评 PCK@0.05</small></div>
        <div><b class="num">${latency == null ? '—' : fmtMs(latency)}</b><small>基准单图延迟 ms</small></div>
      </div>
      ${err}
      <a class="text-link" href="#/user/demo/${s.key}">在用户端测试 <span>→</span></a>
    </article>`;
  }).join('');
}

function renderAdminDatasets() {
  const el = document.getElementById('adminDatasets');
  if (!el || !APP.benchmark) return;
  el.innerHTML = ['hand', 'face', 'ear'].map((ds) => {
    const meta = APP.benchmark.dataset_meta[ds];
    const s = meta.splits;
    const total = s.train + s.val + s.test;
    const samples = (APP.benchmark.samples[ds] || []).length;
    return `<article class="admin-data-card">
      <div class="adc-head"><strong>${DATASET_NAMES[ds]}</strong><span>${meta.points} 点</span></div>
      <div class="adc-stats">
        <div><b class="num">${meta.images.toLocaleString()}</b><small>图像总数</small></div>
        <div><b class="num">${samples}</b><small>测试样张</small></div>
        <div><b class="num">${s.test}</b><small>测试划分</small></div>
      </div>
      <div class="ds-splitbar"><i class="tr" style="width:${(s.train / total) * 100}%"></i><i class="va" style="width:${(s.val / total) * 100}%"></i><i class="te" style="width:${(s.test / total) * 100}%"></i></div>
      <div class="adc-foot"><span>训练 ${s.train} / 验证 ${s.val} / 测试 ${s.test}</span><a href="#/admin/data">查看样张 <span>→</span></a></div>
    </article>`;
  }).join('');
}

/* ---------------- user guide ---------------- */
let guideRenderToken = 0;

function renderGuide() {
  if (!APP.points) return;
  const m = Guide.modality;
  document.querySelectorAll('#guideTabs button').forEach((b) => b.classList.toggle('active', b.dataset.modality === m));
  const list = APP.points[m] || [];
  const container = document.getElementById('guideList');
  if (container) {
    container.innerHTML = list.map((p, i) => `
      <article class="guide-card">
        <div class="gc-top">
          <span class="gc-no num">${String(i + 1).padStart(2, '0')}</span>
          <div class="gc-title"><strong>${esc(p.name || p.code)}</strong><span>${esc(p.code)}</span></div>
        </div>
        <p><b>位置</b>${esc(p.location || '—')}</p>
        <p><b>取穴</b>${esc(p.how || '—')}</p>
        <p><b>${m === 'hand' ? '常用主治' : '说明'}</b>${esc(p.indication || '—')}</p>
      </article>`).join('');
  }

  const title = document.getElementById('guideMediaTitle');
  if (title) title.textContent = `${DATASET_NAMES[m]}测试样张`;
  const tryLink = document.getElementById('guideTry');
  if (tryLink) tryLink.href = `#/user/demo/${m}`;

  const metaEl = document.getElementById('guideMeta');
  if (metaEl) {
    const points = APP.benchmark?.dataset_meta?.[m]?.points;
    metaEl.textContent = points ? `${DATASET_NAMES[m]} · ${points} 个点位` : DATASET_NAMES[m];
  }

  const img = document.getElementById('guideImage');
  const overlay = document.getElementById('guideOverlay');
  const stage = document.getElementById('guideStage');
  const sample = APP.benchmark?.samples?.[m]?.[0];
  if (!img || !overlay || !sample) return;
  const token = ++guideRenderToken;
  const apply = () => {
    if (token !== guideRenderToken) return;
    if (stage && img.naturalWidth) stage.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
    const pts = sample.points.filter((p) => p.v);
    const H = 1000 * (img.naturalHeight / img.naturalWidth || 0.75);
    overlay.setAttribute('viewBox', `0 0 1000 ${H}`);
    overlay.innerHTML = pts.map((p, i) => `<circle cx="${p.x * 1000}" cy="${p.y * H}" r="15" fill="#B23A2C" stroke="#fff" stroke-width="3"/><text x="${p.x * 1000}" y="${p.y * H + 5}" text-anchor="middle" fill="#fff" font-size="15" font-family="Bahnschrift, sans-serif">${i + 1}</text>`).join('');
  };
  if (img.getAttribute('src') !== sample.file) {
    img.onload = apply;
    img.src = sample.file;
  } else if (img.complete && img.naturalWidth) {
    apply();
  } else {
    img.onload = apply;
  }
}

/* ---------------- system info ---------------- */
function renderSystemInfo() {
  const el = document.getElementById('sysRuntime');
  if (!el) return;
  const engine = APP.engine || {};
  const ready = Object.entries(engine.models || {})
    .map(([k, v]) => `${DATASET_NAMES[k] || k}${v.ready ? '就绪' : '未就绪'}`)
    .join(' · ');
  el.innerHTML = `
    <div class="runtime-row"><span>推理设备</span><b>${esc(engine.device || '—')}</b></div>
    <div class="runtime-row"><span>模型状态</span><b>${engine.ok ? esc(ready) : '服务未连接'}</b></div>
    <div class="runtime-row"><span>推理接口</span><b>/api/predict · /ws/predict</b></div>
    <div class="runtime-row"><span>权重自评</span><b>手 0.665 · 面 0.857 · 耳 0.865</b></div>`;
}

/* ---------------- lab ---------------- */
function renderLab() {
  if (!APP.benchmark) return;
  if (!splitAvailability(Lab.dataset).includes(Lab.split)) Lab.split = 'grouped';
  // header controls
  document.querySelectorAll('#labDataset button').forEach((b) => b.classList.toggle('active', b.dataset.dataset === Lab.dataset));
  const splitEl = document.getElementById('labSplit');
  const splits = splitAvailability(Lab.dataset);
  splitEl.innerHTML = splits.map((s) => `<button data-split="${s}" class="${s === Lab.split ? 'active' : ''}">${SPLIT_NAMES[s] || s}</button>`).join('');
  splitEl.style.display = splits.length > 1 ? '' : 'none';
  splitEl.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { Lab.split = b.dataset.split; renderLab(); }));
  document.querySelectorAll('#labMetric button').forEach((b) => b.classList.toggle('active', b.dataset.metric === Lab.metric));

  renderLabKpis();
  renderRankChart();
  renderScatter();
  renderHeat();
  renderTable();

  const select = document.getElementById('heatModel');
  const models = sortedModels(Lab.dataset, Lab.split, 'pck05');
  if (!Lab.heatModel || !models.includes(Lab.heatModel)) Lab.heatModel = DEPLOY[Lab.dataset].id;
  select.innerHTML = models.map((id) => `<option value="${id}" ${id === Lab.heatModel ? 'selected' : ''}>${esc(modelDisplay(id))}</option>`).join('');
  select.onchange = () => { Lab.heatModel = select.value; renderHeat(); };
}

function renderLabKpis() {
  const el = document.getElementById('labKpis');
  const ds = Lab.dataset, split = Lab.split;
  const rows = APP.benchmark.results[ds][split];
  const ids = Object.keys(rows);
  const bestPck = [...ids].sort((a, b) => rows[b].pck05.mean - rows[a].pck05.mean)[0];
  const bestNme = [...ids].sort((a, b) => rows[a].nme.mean - rows[b].nme.mean)[0];
  const bestAuc = [...ids].sort((a, b) => rows[b].auc_pck.mean - rows[a].auc_pck.mean)[0];
  const strong = ids.filter((id) => (rows[id].pck05?.mean ?? 0) >= 0.5);
  const fastest = [...(strong.length ? strong : ids)].sort((a, b) => modelMeta(a).latency_ms - modelMeta(b).latency_ms)[0];
  const seeds = rows[bestPck].pck05.n;
  el.innerHTML = `
    <div class="kpi-card"><span>最优 PCK@0.05</span><strong>${fmt(rows[bestPck].pck05.mean)}</strong><small>${esc(modelDisplay(bestPck))} · ${seeds} 个种子</small></div>
    <div class="kpi-card"><span>最低 NME</span><strong>${fmt(rows[bestNme].nme.mean)}</strong><small>${esc(modelDisplay(bestNme))}</small></div>
    <div class="kpi-card"><span>最高 AUC-PCK</span><strong>${fmt(rows[bestAuc].auc_pck.mean)}</strong><small>${esc(modelDisplay(bestAuc))}</small></div>
    <div class="kpi-card"><span>最快单图</span><strong>${fmtMs(modelMeta(fastest).latency_ms)}<i style="font-size:12px;font-style:normal;color:var(--muted)"> ms</i></strong><small>${esc(modelDisplay(fastest))} · 参数量 ${fmtParams(modelMeta(fastest).params_M)}</small></div>`;
}

function renderRankChart() {
  const el = document.getElementById('rankChart');
  const ds = Lab.dataset, split = Lab.split, metric = Lab.metric;
  const models = sortedModels(ds, split, metric).slice(0, 12);
  const lower = LOWER_BETTER.has(metric);
  const rows = models.map((id) => {
    const r = APP.benchmark.results[ds][split][id];
    return {
      id, name: modelDisplay(id), family: isDetection(id) ? 'det' : 'kp',
      value: r[metric]?.mean ?? 0, std: r[metric]?.std ?? 0,
    };
  });
  rankBars(el, rows, {
    lowerBetter: lower,
    maxValue: lower ? null : 1,
    format: (v) => fmt(v, 4),
    stdFormat: (v) => fmt(v, 3),
    aria: `${DATASET_NAMES[ds]} ${METRIC_NAMES[metric]} 排名`,
    onClick: (row) => openModelModal(row.id),
  });
}

function renderScatter() {
  const el = document.getElementById('scatterChart');
  const ds = Lab.dataset, split = Lab.split;
  const rows = Object.entries(APP.benchmark.results[ds][split]).map(([id, r]) => ({
    id, name: modelDisplay(id), x: modelMeta(id).latency_ms, y: r.pck05.mean,
    r: modelMeta(id).params_M, params: modelMeta(id).params_M,
    family: isDetection(id) ? 'det' : 'kp',
  }));
  scatterPlot(el, rows, { onClick: (row) => openModelModal(row.id) });
}

function renderHeat() {
  const el = document.getElementById('heatChart');
  const pp = APP.benchmark.per_point?.[Lab.dataset]?.[Lab.split];
  if (!pp) {
    el.innerHTML = `<p class="result-empty" style="padding:24px 6px">该划分未提供逐穴位结果。切换到帧组划分或严格跨会话查看。</p>`;
    return;
  }
  const models = sortedModels(Lab.dataset, Lab.split, 'pck05').map((id) => ({ id, name: modelDisplay(id) }));
  if (!Lab.heatModel) Lab.heatModel = DEPLOY[Lab.dataset].id;
  heatGrid(el, {
    models, points: pp.points, values: pp.values, selected: Lab.heatModel,
    onSelect: (id) => { Lab.heatModel = id; document.getElementById('heatModel').value = id; renderHeat(); },
  });
}

function renderTable() {
  const table = document.getElementById('resultTable');
  const ds = Lab.dataset, split = Lab.split;
  const splits_len = splitAvailability(ds).length;
  const rows = APP.benchmark.results[ds][split];
  const ids = Object.keys(rows);
  const cols = [
    { key: 'model', label: '模型' },
    { key: 'nme', label: 'NME ↓' },
    { key: 'pck01', label: 'PCK@0.01 ↑' },
    { key: 'pck02', label: 'PCK@0.02 ↑' },
    { key: 'pck05', label: 'PCK@0.05 ↑' },
    { key: 'pck10', label: 'PCK@0.10 ↑' },
    { key: 'auc_pck', label: 'AUC ↑' },
    { key: 'fail10', label: 'Fail↓' },
    { key: 'params', label: '参数(M)' },
    { key: 'latency', label: '延迟(ms)' },
    { key: 'seeds', label: '种子' },
  ];
  const thead = table.querySelector('thead');
  thead.innerHTML = `<tr>${cols.map((c) => `<th data-key="${c.key}">${c.label}${Lab.sort.key === c.key ? (Lab.sort.dir === 1 ? ' ↑' : ' ↓') : ''}</th>`).join('')}</tr>`;
  thead.querySelectorAll('th').forEach((th) => th.addEventListener('click', () => {
    const k = th.dataset.key;
    if (k === 'model') return;
    if (Lab.sort.key === k) Lab.sort.dir *= -1; else { Lab.sort.key = k; Lab.sort.dir = LOWER_BETTER.has(k) ? 1 : -1; }
    renderTable();
  }));

  const metricKeys = ['nme', 'pck01', 'pck02', 'pck05', 'pck10', 'auc_pck', 'fail10'];
  const best = {}, second = {};
  metricKeys.forEach((k) => {
    const sorted = [...ids].sort((a, b) => LOWER_BETTER.has(k) ? rows[a][k].mean - rows[b][k].mean : rows[b][k].mean - rows[a][k].mean);
    best[k] = sorted[0];
    second[k] = sorted[1];
  });

  const key = Lab.sort.key;
  const sortedIds = [...ids].sort((a, b) => {
    if (key === 'params') return Lab.sort.dir * (modelMeta(a).params_M - modelMeta(b).params_M);
    if (key === 'latency') return Lab.sort.dir * (modelMeta(a).latency_ms - modelMeta(b).latency_ms);
    if (key === 'seeds') return Lab.sort.dir * (rows[a].seeds - rows[b].seeds);
    return Lab.sort.dir * ((rows[a][key]?.mean ?? 0) - (rows[b][key]?.mean ?? 0));
  });

  const cell = (id, k) => {
    const v = rows[id][k]?.mean;
    const cls = best[k] === id ? 'best' : (second[k] === id ? 'second' : '');
    return `<td class="${cls}">${fmt(v)}</td>`;
  };
  table.querySelector('tbody').innerHTML = sortedIds.map((id) => `
    <tr>
      <td><span class="model-cell"><button class="model-name-btn" data-model="${id}" style="border:0;background:none;padding:0;font:inherit;cursor:pointer">${esc(modelDisplay(id))}</button><span class="family-tag">${isDetection(id) ? 'DET' : 'KP'}</span></span></td>
      ${cell(id, 'nme')}${cell(id, 'pck01')}${cell(id, 'pck02')}${cell(id, 'pck05')}${cell(id, 'pck10')}${cell(id, 'auc_pck')}${cell(id, 'fail10')}
      <td>${fmt(modelMeta(id).params_M, 2)}</td>
      <td>${fmt(modelMeta(id).latency_ms, modelMeta(id).latency_ms >= 10 ? 1 : 2)}</td>
      <td>${rows[id].seeds}</td>
    </tr>`).join('');
  table.querySelectorAll('[data-model]').forEach((b) => b.addEventListener('click', () => openModelModal(b.dataset.model)));

  document.getElementById('tableCaption').textContent = `${DATASET_NAMES[ds]} · ${SPLIT_NAMES[split]} · ${rows[ids[0]].seeds} 个种子`;
  let note = SPLIT_NOTE[split] + ' 粗体为该列最优，下划线为次优。点击表头排序。';
  if (splits_len === 1) note += ' 该部位主表采用帧组划分；官方划分样本数与泄漏审计见数据集页。';
  document.getElementById('tableNote').textContent = note;
}

function exportCsv() {
  const ds = Lab.dataset, split = Lab.split;
  const rows = APP.benchmark.results[ds][split];
  const header = ['dataset', 'split', 'model', 'nme', 'nme_std', 'pck01', 'pck02', 'pck05', 'pck05_std', 'pck10', 'auc_pck', 'fail10', 'params_M', 'latency_ms', 'seeds'];
  const lines = [header.join(',')];
  Object.keys(rows).forEach((id) => {
    const r = rows[id];
    lines.push([ds, split, modelDisplay(id), fmt(r.nme.mean), fmt(r.nme.std), fmt(r.pck01.mean), fmt(r.pck02.mean), fmt(r.pck05.mean), fmt(r.pck05.std), fmt(r.pck10.mean), fmt(r.auc_pck.mean), fmt(r.fail10.mean), modelMeta(id).params_M.toFixed(2), modelMeta(id).latency_ms.toFixed(3), r.seeds].join(','));
  });
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `acupoint_${ds}_${split}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  toast('CSV 已导出');
}

function openModelModal(id) {
  const ds = Lab.dataset, split = Lab.split;
  const r = result(ds, split, id);
  if (!r) return;
  const meta = modelMeta(id);
  const pp = APP.benchmark.per_point?.[ds]?.[split];
  const points = pp?.points || [];
  const vals = pp?.values?.[id] || {};
  const thresholds = [['pck01', 'PCK@0.01'], ['pck02', 'PCK@0.02'], ['pck05', 'PCK@0.05'], ['pck10', 'PCK@0.10']];
  const html = `
    <div class="modal-head">
      <div>
        <h3>${esc(modelDisplay(id))}</h3>
        <p>${DATASET_NAMES[ds]} · ${SPLIT_NAMES[split]} · ${r.seeds} 个随机种子</p>
      </div>
      <span class="family-tag">${isDetection(id) ? 'DETECTION' : 'KEYPOINT'}</span>
    </div>
    <div class="modal-kpis">
      <div><b>${fmt(r.nme.mean)}</b><small>NME</small></div>
      <div><b>${fmt(r.pck05.mean)}</b><small>PCK@0.05</small></div>
      <div><b>${fmt(r.auc_pck.mean)}</b><small>AUC-PCK</small></div>
      <div><b>${fmt(r.fail10.mean)}</b><small>Fail@0.1</small></div>
    </div>
    <table class="modal-table">
      <thead><tr><th>阈值</th><th>均值</th><th>标准差</th></tr></thead>
      <tbody>${thresholds.map(([k, n]) => `<tr><td>${n}</td><td>${fmt(r[k].mean)}</td><td>${fmt(r[k].std)}</td></tr>`).join('')}
      <tr><td>参数量</td><td>${fmtParams(meta.params_M)}</td><td>—</td></tr>
      <tr><td>单图延迟</td><td>${fmtMs(meta.latency_ms)} ms</td><td>—</td></tr></tbody>
    </table>
    ${points.length ? `<div class="modal-note" style="margin-top:20px"><b>逐穴位 PCK@0.05</b></div>
    <div style="display:grid;grid-template-columns:repeat(${Math.min(points.length, 7)},1fr);gap:6px;margin-top:8px">
      ${points.map((p) => { const v = vals[p]; return `<div style="border:1px solid var(--line);padding:7px 8px;border-radius:2px"><span style="font-family:var(--num);font-size:9px;color:var(--muted-2)">${p.toUpperCase()}</span><b style="display:block;font-family:var(--num);font-size:14px">${v == null ? '—' : (v * 100).toFixed(1) + '%'}</b></div>`; }).join('')}
    </div>` : ''}
    <p class="modal-note">数值由逐图预测重算，均值与标准差来自 ${r.seeds} 个种子。${SPLIT_NOTE[split]}</p>`;
  openModal(html);
  document.querySelectorAll('#modelModal [data-close]').forEach((b) => b.onclick = closeModal);
}

/* ---------------- datasets ---------------- */
function renderData() {
  if (!APP.benchmark) return;
  const el = document.getElementById('datasetCards');
  el.innerHTML = ['hand', 'face', 'ear'].map((ds) => {
    const meta = APP.benchmark.dataset_meta[ds];
    const s = meta.splits;
    const total = s.train + s.val + s.test;
    const bestId = sortedModels(ds, 'grouped', 'pck05')[0];
    return `<article class="dataset-card">
      <div class="ds-head"><div><strong>${DATASET_NAMES[ds]}</strong><div style="font-size:10px;color:var(--muted-2);font-family:var(--num);letter-spacing:.08em;margin-top:3px">${esc(meta.source_name)}</div></div><span>${meta.points} POINTS</span></div>
      <div class="ds-body">
        <div class="ds-stats">
          <div><b>${meta.images.toLocaleString()}</b><small>图像总数</small></div>
          <div><b>${meta.points}</b><small>点位数</small></div>
          <div><b>${fmt(result(ds, 'grouped', bestId)?.pck05?.mean)}</b><small>最优 PCK@0.05 · ${esc(modelDisplay(bestId))}</small></div>
        </div>
        <div class="ds-splitbar"><i class="tr" style="width:${(s.train / total) * 100}%"></i><i class="va" style="width:${(s.val / total) * 100}%"></i><i class="te" style="width:${(s.test / total) * 100}%"></i></div>
        <div class="ds-legend"><span class="tr">训练 ${s.train}</span><span class="va">验证 ${s.val}</span><span class="te">测试 ${s.test}</span></div>
        <div class="ds-source"><a href="${meta.source}" target="_blank" rel="noopener">数据集主页</a><span>官方 ${meta.official.train} / ${meta.official.val} / ${meta.official.test}</span></div>
      </div>
    </article>`;
  }).join('');
  renderGallery();
}

function renderGallery() {
  const el = document.getElementById('galleryGrid');
  const list = APP.benchmark.samples[Gallery.dataset] || [];
  el.innerHTML = list.map((s, i) => {
    const n = s.points.filter((p) => p.v).length;
    return `<button class="gallery-item" data-idx="${i}">
      <img src="${s.file}" alt="测试样张 ${i + 1}" loading="lazy">
      <span class="gallery-count">${n} 点</span>
      <span class="gallery-label">${s.side === 'dorsum' ? 'HAND · DORSUM' : s.side === 'palm' ? 'HAND · PALM' : DATASET_NAMES[Gallery.dataset].toUpperCase()}</span>
    </button>`;
  }).join('');
  el.querySelectorAll('[data-idx]').forEach((b) => b.addEventListener('click', () => openLightbox(parseInt(b.dataset.idx, 10))));
  document.querySelectorAll('#galleryFilter button').forEach((b) => b.classList.toggle('active', b.dataset.dataset === Gallery.dataset));
}

function openLightbox(idx) {
  const s = APP.benchmark.samples[Gallery.dataset][idx];
  if (!s) return;
  const box = document.getElementById('lightbox');
  const img = document.getElementById('lightboxImg');
  const overlay = document.getElementById('lightboxOverlay');
  img.src = s.file;
  img.onload = () => {
    overlay.innerHTML = s.points.filter((p) => p.v).map((p) => {
      const meta = pointMeta(Gallery.dataset, p.name);
      const label = meta && !String(meta.name).includes('点位') ? p.name : '';
      return `<div class="lb-dot" style="left:${p.x * 100}%;top:${p.y * 100}%"><span>${esc(label || p.name)}</span></div>`;
    }).join('');
  };
  document.getElementById('lightboxCaption').textContent = `${DATASET_NAMES[Gallery.dataset]}测试样张 · 人工标注 ${s.points.filter((p) => p.v).length} 点${s.side ? ' · ' + (s.side === 'dorsum' ? '手背' : '手心') : ''}`;
  box.hidden = false;
  document.body.classList.add('locked');
}

/* ---------------- reveals ---------------- */
let revealObserver = null;
function observeReveals(root = document) {
  if (!('IntersectionObserver' in window)) {
    root.querySelectorAll('.reveal').forEach((el) => el.classList.add('in'));
    return;
  }
  if (!revealObserver) {
    revealObserver = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); revealObserver.unobserve(e.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
  }
  root.querySelectorAll('.reveal:not(.in)').forEach((el) => revealObserver.observe(el));
}

function animateCounters() {
  document.querySelectorAll('[data-count]').forEach((el) => {
    if (el.dataset.done) return;
    el.dataset.done = '1';
    const target = parseInt(el.dataset.count, 10);
    const t0 = performance.now();
    const dur = 1300;
    const tick = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      const e = 1 - Math.pow(1 - t, 3);
      el.textContent = Math.round(target * e).toLocaleString();
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

/* ---------------- boot ---------------- */
async function boot() {
  await Auth.load();
  // nav
  document.getElementById('navToggle').addEventListener('click', () => {
    const nav = document.getElementById('mainNav');
    const open = nav.classList.toggle('open');
    document.getElementById('navToggle').setAttribute('aria-expanded', String(open));
  });
  window.addEventListener('scroll', () => {
    document.getElementById('siteHeader').classList.toggle('scrolled', window.scrollY > 8);
  }, { passive: true });
  window.addEventListener('hashchange', route);

  // hero tabs / shuffle
  document.querySelectorAll('#heroTabs button').forEach((b) => b.addEventListener('click', () => {
    Hero.modality = b.dataset.modality;
    Hero.index = 0;
    renderHero();
  }));
  document.getElementById('heroSamples').addEventListener('click', () => {
    Hero.index = (Hero.index + 1) % Math.max(1, heroList().length);
    renderHero();
  });

  // lab controls
  document.querySelectorAll('#labDataset button').forEach((b) => b.addEventListener('click', () => {
    Lab.dataset = b.dataset.dataset;
    Lab.split = 'grouped';
    Lab.heatModel = null;
    renderLab();
  }));
  document.querySelectorAll('#labMetric button').forEach((b) => b.addEventListener('click', () => {
    Lab.metric = b.dataset.metric;
    document.querySelectorAll('#labMetric button').forEach((x) => x.classList.toggle('active', x === b));
    renderRankChart();
  }));
  document.getElementById('btnCsv').addEventListener('click', exportCsv);

  // gallery filter
  document.querySelectorAll('#galleryFilter button').forEach((b) => b.addEventListener('click', () => {
    Gallery.dataset = b.dataset.dataset;
    renderGallery();
  }));

  // user guide tabs
  document.querySelectorAll('#guideTabs button').forEach((b) => b.addEventListener('click', () => {
    Guide.modality = b.dataset.modality;
    renderGuide();
  }));

  // modal & lightbox close
  document.querySelectorAll('#modelModal [data-close], #lightbox [data-close]').forEach((b) => b.addEventListener('click', () => {
    closeModal();
    document.getElementById('lightbox').hidden = true;
    document.body.classList.remove('locked');
  }));
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeModal();
      document.getElementById('lightbox').hidden = true;
      document.body.classList.remove('locked');
    }
  });
  document.getElementById('lightbox').addEventListener('click', (e) => {
    if (e.target.id === 'lightbox' || e.target.closest('.lightbox-close')) {
      document.getElementById('lightbox').hidden = true;
      document.body.classList.remove('locked');
    }
  });

  // data
  const ok = await loadAppData();
  if (!ok) {
    toast('基准数据加载失败，请通过 start.bat 启动站点', 'error');
    document.getElementById('modalityGrid').innerHTML = '<p class="result-empty">数据未加载。</p>';
  } else {
    renderHome();
    observeReveals();
    animateCounters();
  }
  checkEngine();
  setInterval(checkEngine, 45000);
  route();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
else boot();
