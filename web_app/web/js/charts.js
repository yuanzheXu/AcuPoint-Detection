/* Dependency-free SVG charts. */
const SVG_NS = 'http://www.w3.org/2000/svg';
let TIP_EL = null;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}
function tip() {
  if (!TIP_EL) TIP_EL = document.getElementById('tooltip');
  return TIP_EL;
}
function showTip(x, y, html) {
  const t = tip();
  if (!t) return;
  t.innerHTML = html;
  t.hidden = false;
  t.style.left = x + 'px';
  t.style.top = y + 'px';
}
function hideTip() { const t = tip(); if (t) t.hidden = true; }
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

/* Horizontal ranked bars with ± std error whiskers. */
function rankBars(container, rows, opts = {}) {
  const {
    width = 720, rowH = 30, padL = 128, padR = 92, padT = 24, padB = 10,
    lowerBetter = false, format = (v) => v.toFixed(4), stdFormat = (v) => v.toFixed(3),
    onClick = null, emptyText = '暂无数据', maxValue = null,
  } = opts;
  container.innerHTML = '';
  if (!rows.length) {
    container.innerHTML = `<p class="result-empty">${emptyText}</p>`;
    return;
  }
  const height = padT + rows.length * rowH + padB;
  const plotW = width - padL - padR;
  const max = maxValue ?? (lowerBetter ? Math.max(...rows.map((r) => r.value)) * 1.08 || 1 : 1);
  const min = lowerBetter ? 0 : 0;
  const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': opts.aria || '模型排名图' });

  // grid
  const ticks = lowerBetter ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.25, 0.5, 0.75, 1];
  ticks.forEach((t) => {
    const x = padL + plotW * t;
    svg.appendChild(svgEl('line', { x1: x, y1: padT - 8, x2: x, y2: height - padB, stroke: css('--line'), 'stroke-width': 0.8, 'stroke-dasharray': t === 0 ? '0' : '2 4' }));
    const label = svgEl('text', { x, y: padT - 14, 'text-anchor': 'middle', fill: css('--muted-2'), 'font-size': 9, 'font-family': 'var(--num)' });
    label.textContent = lowerBetter ? (t * max).toFixed(2) : t.toFixed(2);
    svg.appendChild(label);
  });

  rows.forEach((row, i) => {
    const y = padT + i * rowH + rowH / 2;
    const v = row.value ?? 0;
    const frac = Math.max(0, Math.min(1, lowerBetter ? v / max : v / max));
    const barW = plotW * frac;
    const g = svgEl('g', { class: 'rank-row', style: 'cursor:pointer' });
    const label = svgEl('text', { x: padL - 12, y: y + 3.5, 'text-anchor': 'end', fill: i === 0 ? css('--ink') : css('--ink-2'), 'font-size': 11, 'font-family': 'var(--sans)' });
    label.textContent = row.name;
    g.appendChild(label);

    const track = svgEl('rect', { x: padL, y: y - 7, width: plotW, height: 14, rx: 1, fill: css('--paper-2') });
    g.appendChild(track);
    const bar = svgEl('rect', { x: padL, y: y - 5, width: 0, height: 10, rx: 1, fill: i === 0 ? css('--red') : (row.family === 'det' ? css('--green-2') : css('--ink-2')), opacity: i === 0 ? 1 : 0.62, style: 'transition:width .9s cubic-bezier(.2,.7,.2,1)' });
    g.appendChild(bar);
    requestAnimationFrame(() => { requestAnimationFrame(() => { bar.setAttribute('width', Math.max(barW, 1)); }); });

    if (row.std != null && !Number.isNaN(row.std)) {
      const cx = padL + barW;
      const half = 3;
      g.appendChild(svgEl('line', { x1: cx, y1: y - half - 2, x2: cx, y2: y + half + 2, stroke: i === 0 ? css('--red') : css('--muted'), 'stroke-width': 1 }));
      g.appendChild(svgEl('line', { x1: cx - 4, y1: y - half - 2, x2: cx + 4, y2: y - half - 2, stroke: i === 0 ? css('--red') : css('--muted'), 'stroke-width': 1 }));
      g.appendChild(svgEl('line', { x1: cx - 4, y1: y + half + 2, x2: cx + 4, y2: y + half + 2, stroke: i === 0 ? css('--red') : css('--muted'), 'stroke-width': 1 }));
    }

    const val = svgEl('text', { x: width - 8, y: y + 3.5, 'text-anchor': 'end', fill: i === 0 ? css('--red') : css('--muted'), 'font-size': 10.5, 'font-family': 'var(--num)' });
    val.textContent = format(v) + (row.std != null ? ' ± ' + stdFormat(row.std) : '');
    g.appendChild(val);

    g.addEventListener('mousemove', (ev) => {
      showTip(ev.clientX, ev.clientY, `${row.name} · ${format(v)}${row.std != null ? ' ± ' + stdFormat(row.std) : ''}`);
    });
    g.addEventListener('mouseleave', hideTip);
    if (onClick) g.addEventListener('click', () => onClick(row));
    svg.appendChild(g);
  });

  container.appendChild(svg);
}

/* Accuracy / latency scatter, bubble = parameter count. */
function scatterPlot(container, rows, opts = {}) {
  const { width = 520, height = 340, padL = 46, padR = 18, padT = 18, padB = 38, onClick = null } = opts;
  container.innerHTML = '';
  if (!rows.length) { container.innerHTML = '<p class="result-empty">暂无数据</p>'; return; }
  const xs = rows.map((r) => Math.max(r.x, 0.01));
  const xmin = Math.min(...xs) * 0.75;
  const xmax = Math.max(...xs) * 1.35;
  const lx = (v) => Math.log10(Math.max(v, xmin));
  const x0 = lx(xmin), x1 = lx(xmax);
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const px = (v) => padL + ((lx(v) - x0) / (x1 - x0)) * plotW;
  const py = (v) => padT + (1 - v) * plotH;

  const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': '精度与延迟散点图' });

  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    const y = py(t);
    svg.appendChild(svgEl('line', { x1: padL, y1: y, x2: width - padR, y2: y, stroke: css('--line'), 'stroke-width': 0.7, 'stroke-dasharray': t === 0 ? '0' : '2 4' }));
    const lab = svgEl('text', { x: padL - 8, y: y + 3, 'text-anchor': 'end', fill: css('--muted-2'), 'font-size': 9, 'font-family': 'var(--num)' });
    lab.textContent = t.toFixed(2).replace(/\.?0+$/, '') || '0';
    svg.appendChild(lab);
  });
  [0.1, 1, 10, 100].filter((t) => t >= xmin && t <= xmax).forEach((t) => {
    const x = px(t);
    svg.appendChild(svgEl('line', { x1: x, y1: padT, x2: x, y2: height - padB, stroke: css('--line'), 'stroke-width': 0.7, 'stroke-dasharray': '2 4' }));
    const lab = svgEl('text', { x, y: height - padB + 14, 'text-anchor': 'middle', fill: css('--muted-2'), 'font-size': 9, 'font-family': 'var(--num)' });
    lab.textContent = t >= 1 ? t + ' ms' : t + '';
    svg.appendChild(lab);
  });
  const ylab = svgEl('text', { x: 10, y: padT + plotH / 2, transform: `rotate(-90 10 ${padT + plotH / 2})`, 'text-anchor': 'middle', fill: css('--muted-2'), 'font-size': 9, 'font-family': 'var(--num)' });
  ylab.textContent = 'PCK@0.05';
  svg.appendChild(ylab);
  const xlab = svgEl('text', { x: padL + plotW / 2, y: height - 2, 'text-anchor': 'middle', fill: css('--muted-2'), 'font-size': 9, 'font-family': 'var(--num)' });
  xlab.textContent = '单图延迟（对数）';
  svg.appendChild(xlab);

  const labelled = [...rows].sort((a, b) => b.y - a.y).slice(0, 3).map((r) => r.id);
  const boxes = [];
  const placedLabels = [];
  rows.forEach((r) => {
    const x = px(Math.max(r.x, xmin)), y = py(r.y);
    const rad = Math.max(4, Math.min(11, 3 + Math.sqrt(Math.max(r.r || 1, 0.01)) * 1.05));
    const color = r.family === 'det' ? css('--green-2') : css('--red');
    const g = svgEl('g', { style: 'cursor:pointer' });
    const c = svgEl('circle', { cx: x, cy: y, r: rad, fill: color, 'fill-opacity': 0.72, stroke: css('--card'), 'stroke-width': 1.5 });
    g.appendChild(c);
    if (labelled.includes(r.id)) {
      const tw = r.name.length * 5.2 + 8;
      const cands = [
        { x: x + rad + 4, y: y - 10, ax: 'start' },
        { x: x - rad - 4, y: y - 10, ax: 'end' },
        { x: x + rad + 4, y: y + 14, ax: 'start' },
        { x: x - rad - 4, y: y + 14, ax: 'end' },
      ];
      let pick = cands[0];
      for (const cnd of cands) {
        const lx = cnd.ax === 'start' ? cnd.x : cnd.x - tw;
        const rect = { x: lx, y: cnd.y - 8, w: tw, h: 11 };
        if (rect.x < padL || rect.x + rect.w > width - padR) continue;
        if (placedLabels.some((b) => rect.x < b.x + b.w + 2 && rect.x + rect.w > b.x - 2 && Math.abs(rect.y - b.y) < 12)) continue;
        pick = cnd; placedLabels.push(rect); break;
      }
      const t = svgEl('text', { x: pick.x, y: pick.y, 'text-anchor': pick.ax, fill: css('--ink-2'), 'font-size': 8.5, 'font-family': 'var(--num)', style: `paint-order:stroke;stroke:${css('--card')};stroke-width:3px` });
      t.textContent = r.name;
      g.appendChild(t);
    }
    g.addEventListener('mousemove', (ev) => {
      showTip(ev.clientX, ev.clientY, `${r.name} · PCK ${r.y.toFixed(4)} · ${r.x} ms · ${r.params}M`);
    });
    g.addEventListener('mouseleave', hideTip);
    if (onClick) g.addEventListener('click', () => onClick(r));
    svg.appendChild(g);
  });
  container.appendChild(svg);
}

/* Heat grid of per-keypoint values (all models). */
function heatGrid(container, opts) {
  const { models, points, values, selected, onSelect, format = (v) => (v * 100).toFixed(0) } = opts;
  const table = document.createElement('table');
  table.className = 'heat-table';
  const thead = document.createElement('thead');
  const hr = document.createElement('tr');
  const corner = document.createElement('th');
  corner.textContent = '模型 / 点位';
  hr.appendChild(corner);
  points.forEach((p) => {
    const th = document.createElement('th');
    th.textContent = p.toUpperCase();
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = document.createElement('tbody');
  models.forEach((m) => {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.textContent = m.name;
    th.style.textAlign = 'left';
    th.style.fontFamily = 'var(--sans)';
    th.style.fontSize = '10.5px';
    th.style.color = m.id === selected ? css('--red') : css('--ink-2');
    th.style.cursor = 'pointer';
    th.addEventListener('click', () => onSelect && onSelect(m.id));
    tr.appendChild(th);
    points.forEach((p) => {
      const v = values?.[m.id]?.[p];
      const td = document.createElement('td');
      const cell = document.createElement('div');
      cell.className = 'heat-cell';
      if (v == null) { cell.textContent = '—'; cell.style.color = css('--muted-2'); }
      else {
        cell.textContent = format(v);
        const t = Math.max(0, Math.min(1, v));
        const c1 = [239, 233, 220], c2 = [49, 79, 67];
        const mix = (a, b) => Math.round(a + (b - a) * t);
        cell.style.background = `rgb(${mix(c1[0], c2[0])},${mix(c1[1], c2[1])},${mix(c1[2], c2[2])})`;
        cell.style.color = t > 0.66 ? '#F7F3EA' : '#2B2822';
        cell.title = `${m.name} · ${p.toUpperCase()} · ${(v * 100).toFixed(1)}%`;
      }
      if (m.id === selected) { cell.style.outline = '1.5px solid ' + css('--red'); cell.style.outlineOffset = '-1.5px'; }
      td.appendChild(cell);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  container.innerHTML = '';
  container.appendChild(table);
}

/* Small bars used on the home page. */
function miniBars(container, rows, opts = {}) {
  const { format = (v) => v.toFixed(4), max = 1 } = opts;
  container.innerHTML = rows.map((r, i) => `
    <div class="bm-row" title="${esc(r.name)} ${format(r.value)}">
      <span class="bm-name">${esc(r.name)}</span>
      <span class="bm-track"><i style="width:${Math.max(2, (r.value / max) * 100).toFixed(1)}%"></i></span>
      <span class="bm-val">${format(r.value)}</span>
    </div>`).join('');
}
