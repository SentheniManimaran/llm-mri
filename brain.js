const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fx = (v, n = 2) => (v == null ? '–' : v.toFixed(n));
const sg = (v, n = 2) => (v == null ? '–' : (v < 0 ? '−' : '+') + Math.abs(v).toFixed(n));
async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText); return j;
}
/* LLM MRI: Brain tab. A dependency-free 3D renderer on a 2D canvas.
   Uses helpers from index.html / concepts.js ($, vis, trunc, setup, showTip, hideTip, esc, fx, sg, post). */
'use strict';

const BR = {
  d: null, L: 12, T: 0, K: 0, nodes: [], byLayer: [], edges: [], bySrc: [], buckets: [], shell: null,
  kShown: 45, tm: 0, tend: 1, S: 1, playing: false, speed: 1, done: false, selTok: 0, sel: null, hover: null,
  cam: { yaw: 0.5, pitch: 0.22, zoom: 1, tx: 0, ty: 0, tz: 0 }, tw: null, dir: 1,
  W: 900, H: 620, ctx: null, raf: 0, last: 0, drag: null, lastInteract: 0, chips: [], visible: false, busy: false, loaded: false,
  detail: null, dt: null, dtok: 0, open: false, prompt: '',
};
const RATE = 2.6;                       // layers per second at speed 1
const RIBBON = 64;                      // px reserved at the bottom for the word ribbon
const tokHue = t => (t / Math.max(1, BR.T - 1)) * 300;
const layerHue = (l, L) => 190 + 150 * (l - 1) / Math.max(1, L - 1);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const hsla = (h, s, l, a) => `hsla(${Math.round(h) % 360},${s}%,${l}%,${a})`;

function rng(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}

// ---------------------------------------------------------------- geometry of the brain
function buildShell() {
  const r = rng(7), pts = [];
  const gy = (dx, dy, dz) => 1 + 0.055 * Math.sin(11 * dx + 4 * dy) * Math.cos(9 * dz + 3 * dx) + 0.035 * Math.sin(17 * dy - 6 * dz + 2);
  const sph = () => { const u = r() * 6.2832, v = Math.acos(2 * r() - 1); return [Math.sin(v) * Math.cos(u), Math.sin(v) * Math.sin(u), Math.cos(v)]; };
  for (let i = 0; i < 7000; i++) {                       // cerebrum: two hemispheres with folds and a midline fissure
    const [dx, dy, dz] = sph(), g = gy(dx, dy, dz);
    let x = dx * g, y = 0.72 * dy * g, z = 0.55 * dz * g;
    if (z < -0.2) z = -0.2 + (z + 0.2) * 0.45;
    if (Math.abs(y) < 0.04 && z > 0) continue;
    pts.push(x, y, z + 0.05, 0);
  }
  for (let i = 0; i < 2200; i++) {                       // temporal lobes
    const [dx, dy, dz] = sph(), g = gy(dx * 1.3, dy, dz), side = i % 2 ? 1 : -1;
    pts.push(0.12 + 0.48 * dx * g, side * (0.5 + 0.22 * Math.abs(dy)) * (dy < 0 ? 1 : 1) + (side < 0 ? 0 : 0), -0.3 + 0.2 * dz * g, 0);
  }
  for (let i = 0; i < 1600; i++) {                       // cerebellum: finely striped, behind and below
    const [dx, dy, dz] = sph(), st = 1 + 0.05 * Math.sin(46 * dz);
    pts.push(-0.64 + 0.34 * dx * st, 0.46 * dy * st, -0.42 + 0.2 * dz * st, 2);
  }
  for (let i = 0; i < 480; i++) {                         // brainstem
    const a = r() * 6.2832, zz = -0.95 + r() * 0.62;
    pts.push(-0.05 - 0.12 * (-0.33 - zz) + 0.09 * Math.cos(a), 0.09 * Math.sin(a), zz, 3);
  }
  for (let i = 0; i < 1300; i++) {                       // faint interior volume for depth
    const [dx, dy, dz] = sph(), q = Math.cbrt(r()) * 0.93;
    pts.push(dx * q, 0.7 * dy * q, 0.05 + 0.52 * dz * q, 1);
  }
  return Float32Array.from(pts);
}

function neuronPos(l, idx, L) {
  const bx = L > 1 ? -0.8 + (l - 1) / (L - 1) * 1.6 : 0, r = rng(l * 7919 + idx * 104729 + 13);
  for (let a = 0; a < 50; a++) {
    const x = bx + (r() - 0.5) * 0.12, y = (r() * 2 - 1) * 0.66, z = 0.05 + (r() * 2 - 1) * 0.5;
    const e = (x / 0.98) ** 2 + (y / 0.68) ** 2 + ((z - 0.05) / 0.5) ** 2;
    if (e < 0.76 && Math.abs(y) > 0.05) return [x, y, z];
  }
  return [bx, 0.2, 0.05];
}

function proj(x, y, z) {
  const c = BR.cam, dx = x - c.tx, dy = y - c.ty, dz = z - c.tz;
  const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
  const x1 = dx * cy - dy * sy, y1 = dx * sy + dy * cy;
  const y2 = y1 * cp - dz * sp, z2 = y1 * sp + dz * cp;
  const s = 3.4 / (3.4 + y2), k = BR.scale * c.zoom * s;
  return [BR.cx + x1 * k, BR.cy - z2 * k, y2, s * c.zoom];
}

// ---------------------------------------------------------------- building the scene from the API payload
const SPR = {};
function sprite(h, l = 62) {
  h = (Math.round(h / 6) * 6) % 360; const key = h + '_' + l;
  if (SPR[key]) return SPR[key];
  const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d');
  const g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, hsla(h, 100, 93, 1)); g.addColorStop(0.16, hsla(h, 100, l, 0.9)); g.addColorStop(0.5, hsla(h, 95, l - 16, 0.22)); g.addColorStop(1, hsla(h, 90, 40, 0));
  x.fillStyle = g; x.fillRect(0, 0, 64, 64); return (SPR[key] = c);
}

function mkEdge(a, b, v, l, j) {
  const r = rng(j * 977 + 5), T = v.length, s0 = T > 1 ? 1 : 0;
  let vmax = 0; for (let t = s0; t < T; t++) vmax = Math.max(vmax, Math.abs(v[t]));
  const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2, mz = (a.z + b.z) / 2;
  return { a, b, v, l, vmax, s: 0, c: [mx, my + (r() - 0.5) * 0.2, mz + (r() - 0.5) * 0.2] };
}

function build(d) {
  const L = d.n_layers, T = d.tokens.length, K = d.k;
  Object.assign(BR, { d, L, T, K, nodes: [], byLayer: [], edges: [], bySrc: Array.from({ length: L + 1 }, () => []), prompt: $('#prompt').value.trim() });
  for (let l = 1; l <= L; l++) {
    const row = d.acts[l - 1]; let m = 1e-6;
    for (const a of row) for (let t = T > 1 ? 1 : 0; t < T; t++) m = Math.max(m, a[t]);
    const arr = row.map((a, i) => {
      const idx = d.sel[l - 1][i], p = neuronPos(l, idx, L);
      return { l, i, idx, x: p[0], y: p[1], z: p[2], a, norm: a.map(v => Math.pow(clamp(v / m, 0, 1), 0.8)), hue: layerHue(l, L), sx: 0, sy: 0, sr: 0, vis: false };
    });
    BR.byLayer.push(arr); BR.nodes.push(...arr);
  }
  BR.inNode = { x: -1.16, y: 0, z: 0.05, i: -1, l: 0, isIO: true }; BR.outNode = { x: 1.18, y: 0, z: 0.05, i: -1, l: L + 1, isIO: true };
  let j = 0;
  d.edges.forEach(([l, a, b], n) => BR.edges.push(mkEdge(BR.byLayer[l - 1][a], BR.byLayer[l][b], d.edge_vals[n], l, j++)));
  for (let i = 0; i < K; i++) {
    BR.edges.push(mkEdge(BR.inNode, BR.byLayer[0][i], d.input[i], 0, j++));
    BR.edges.push(mkEdge(BR.byLayer[L - 1][i], BR.outNode, d.output[i], L, j++));
  }
  // saturation reference per source layer: 97th percentile of |contribution|
  for (let l = 0; l <= L; l++) {
    const vs = []; BR.edges.forEach(e => { if (e.l === l) for (let t = T > 1 ? 1 : 0; t < T; t++) vs.push(Math.abs(e.v[t])); });
    vs.sort((x, y) => x - y); BR.vref = BR.vref || []; BR.vref[l] = Math.max(1e-6, vs[Math.floor(vs.length * 0.97)] || 1e-6);
  }
  BR.edges.forEach(e => { e.s = clamp(e.vmax / BR.vref[e.l], 0, 1); BR.bySrc[e.l].push(e); });
  BR.buckets = [[], [], [], []]; BR.edges.forEach(e => BR.buckets[Math.min(3, Math.floor(e.s * 4))].push(e));
  const gapLayers = clamp((14 * RATE - (L + 2.5)) / Math.max(1, T - 1), 0.3, 1.2);
  BR.S = gapLayers; BR.tend = ((T - 1) * gapLayers + L + 1 + 1.8) / RATE;
  BR.selTok = T - 1;
}

const shown = n => n.isIO || n.i < BR.kShown;

// ---------------------------------------------------------------- loading and control
BR.show = function () {
  BR.visible = true; BR.ctx = $('#cBrain').getContext('2d'); if (!BR.shell) BR.shell = buildShell();
  BR.resize(); cancelAnimationFrame(BR.raf); BR.last = performance.now(); BR.raf = requestAnimationFrame(frame);
  if (!BR.loaded && !BR.busy) BR.run();
};
BR.hide = function () { BR.visible = false; cancelAnimationFrame(BR.raf); hideTip(); };

BR.resize = function () {
  const c = $('#cBrain'), st = $('#bStage'); if (!c) return;
  const W = Math.max(320, st.clientWidth), H = clamp(Math.round(innerHeight - 340), 440, 780), d = window.devicePixelRatio || 1;
  BR.W = W; BR.H = H; c.width = W * d; c.height = H * d; c.style.height = H + 'px';
  BR.ctx = c.getContext('2d'); BR.ctx.setTransform(d, 0, 0, d, 0, 0);
  BR.cx = W / 2; BR.cy = (H - RIBBON) / 2 + 14; BR.scale = Math.min(W * 0.46, (H - RIBBON) * 0.9) * 0.74;
};

BR.run = async function () {
  if (BR.busy) return;
  const prompt = $('#prompt').value.trim(), st = $('#status'); if (!prompt) { st.className = 'err'; st.textContent = 'Type a prompt first.'; return; }
  BR.busy = true; $('#go').disabled = true; st.className = ''; st.textContent = 'Reading the prompt and tracing every neuron…';
  try {
    closeDetail(true);
    const d = await post('/api/brain', { prompt, k: 90 });
    build(d); BR.loaded = true; BR.sel = null; BR.hover = null; BR.tm = 0; BR.done = false; BR.playing = true;
    BR.cam = { yaw: 0.5, pitch: 0.22, zoom: 1, tx: 0, ty: 0, tz: 0 }; BR.tw = null;
    $('#bPlay').textContent = '❚❚ Pause'; $('#bHint').classList.remove('on');
    st.textContent = `${d.tokens.length} tokens · ${d.n_layers} layers · showing the ${BR.kShown} most active neurons per layer · traced in ${d.seconds}s`;
  } catch (e) { st.className = 'err'; st.textContent = 'Could not trace the prompt: ' + e.message; }
  BR.busy = false; $('#go').disabled = false;
};

function onDone() { BR.playing = false; BR.done = true; BR.selTok = BR.T - 1; $('#bPlay').textContent = '▶ Play'; $('#bHint').classList.add('on'); setTimeout(() => $('#bHint').classList.remove('on'), 9000); }
$('#bPlay').onclick = () => {
  if (!BR.d) return;
  if (BR.done || BR.tm >= BR.tend) { BR.tm = 0; BR.done = false; }
  BR.playing = !BR.playing; $('#bPlay').textContent = BR.playing ? '❚❚ Pause' : '▶ Play'; $('#bHint').classList.remove('on');
};
$('#bReplay').onclick = () => { if (!BR.d) return; closeDetail(); BR.tm = 0; BR.done = false; BR.playing = true; $('#bPlay').textContent = '❚❚ Pause'; $('#bHint').classList.remove('on'); };
$('#bSpeed').oninput = e => { BR.speed = +e.target.value; };
$('#bK').oninput = e => { BR.kShown = +e.target.value; $('#bKV').textContent = BR.kShown; };
addEventListener('resize', () => { if (BR.visible) { clearTimeout(BR._rz); BR._rz = setTimeout(() => { BR.resize(); if (BR.open) drawDetail(); }, 100); } });

// ---------------------------------------------------------------- camera
function tween(to, dur, done, mode = 'in') { BR.tw = { t0: performance.now(), dur, from: { ...BR.cam }, to, done, mode }; }
function stepTween(now) {
  const w = BR.tw; if (!w) return;
  const u = clamp((now - w.t0) / w.dur, 0, 1), smooth = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  const fast = 1 - Math.pow(1 - u, 3), slow = Math.pow(u, 2.2), diving = w.mode === 'in';   // dive: pan first, then magnify; exit: pull back first, then pan
  for (const k in w.to) { const e = k === 'zoom' ? (diving ? slow : fast) : (k === 'tx' || k === 'ty' || k === 'tz') ? (diving ? fast : slow) : smooth; BR.cam[k] = w.from[k] + (w.to[k] - w.from[k]) * e; }
  if (u >= 1) { const f = w.done; BR.tw = null; if (f) f(); }
}

const cv = () => $('#cBrain');
cv().onpointerdown = e => { BR.drag = { x: e.clientX, y: e.clientY, moved: 0 }; BR.lastInteract = performance.now(); cv().setPointerCapture(e.pointerId); };
cv().onpointermove = e => {
  const r = cv().getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  if (BR.drag) {
    const dx = e.clientX - BR.drag.x, dy = e.clientY - BR.drag.y; BR.drag.moved += Math.abs(dx) + Math.abs(dy);
    if (BR.drag.moved > 4 && !BR.open && !BR.tw) { BR.cam.yaw += dx * 0.008; BR.cam.pitch = clamp(BR.cam.pitch + dy * 0.006, -1.2, 1.2); cv().classList.add('drag'); }
    BR.drag.x = e.clientX; BR.drag.y = e.clientY; BR.lastInteract = performance.now(); hideTip(); return;
  }
  const n = pickNode(px, py); BR.hover = n; cv().classList.toggle('hot', !!n || !!chipAt(px, py));
  if (n && BR.d) { const t = BR.selTok; showTip(e, `layer ${n.l} · neuron #${n.idx}\nfires ${fx(n.a[t], 2)} on “${vis(BR.d.tokens[t])}”\nclick to zoom in`); } else hideTip();
};
cv().onpointerup = e => {
  const moved = BR.drag ? BR.drag.moved : 99; BR.drag = null; cv().classList.remove('drag');
  if (moved > 4 || BR.open) return;
  const r = cv().getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, ch = chipAt(px, py);
  if (ch != null) { BR.selTok = ch; if (BR.done) { BR.playing = false; } return; }
  const n = pickNode(px, py); if (n) zoomTo(n);
};
cv().onpointerleave = () => { hideTip(); BR.hover = null; };
cv().onwheel = e => { if (BR.open) return; e.preventDefault(); BR.cam.zoom = clamp(BR.cam.zoom * Math.exp(-e.deltaY * 0.0014), 0.6, 12); BR.lastInteract = performance.now(); };

function pickNode(px, py) {
  let best = null, bd = 1e9;
  for (const n of BR.nodes) { if (!n.vis) continue; const d = (n.sx - px) ** 2 + (n.sy - py) ** 2, r = Math.max(7, n.sr * 0.8); if (d < r * r && d < bd) { bd = d; best = n; } }
  return best;
}
function chipAt(px, py) { for (const c of BR.chips) if (px >= c.x && px <= c.x + c.w && py >= BR.H - RIBBON + 12 && py <= BR.H - RIBBON + 38) return c.t; return null; }

// ---------------------------------------------------------------- main loop
function frame(now) {
  if (!BR.visible) return;
  const dt = Math.min(0.05, (now - BR.last) / 1000 || 0); BR.last = now;
  if (BR.d && BR.playing) { BR.tm += dt * BR.speed; if (BR.tm >= BR.tend) { BR.tm = BR.tend; onDone(); } }
  stepTween(now);
  if (!BR.open && !BR.tw && !BR.drag && now - BR.lastInteract > 3500 && BR.cam.zoom < 1.5 && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    BR.cam.yaw += BR.dir * dt * 0.06; if (BR.cam.yaw > 1.0) BR.dir = -1; if (BR.cam.yaw < -0.15) BR.dir = 1;
  }
  try { draw(now / 1000); if (BR.open) drawAnat(now / 1000); } catch (e) { console.error(e); }
  BR.raf = requestAnimationFrame(frame);
}

function activeTokens() {
  const out = [], L = BR.L;
  for (let t = 0; t < BR.T; t++) { const p = (BR.tm - t * BR.S / RATE) * RATE; if (p > -0.7 && p < L + 3.2) out.push({ t, p }); }
  return out;
}
const bump = d => (d < -0.6 ? 0 : d < 0 ? (u => u * u * (3 - 2 * u))((d + 0.6) / 0.6) : Math.exp(-d / 0.85));
const bez = (e, f) => { const u = 1 - f, a = e.a, b = e.b, c = e.c; return [u * u * a.x + 2 * u * f * c[0] + f * f * b.x, u * u * a.y + 2 * u * f * c[1] + f * f * b.y, u * u * a.z + 2 * u * f * c[2] + f * f * b.z]; };

function draw(ts) {
  const x = BR.ctx, W = BR.W, H = BR.H;
  x.globalCompositeOperation = 'source-over'; x.fillStyle = '#04060b'; x.fillRect(0, 0, W, H);
  const bg = x.createRadialGradient(BR.cx, BR.cy, 20, BR.cx, BR.cy, W * 0.55); bg.addColorStop(0, '#0b1623'); bg.addColorStop(1, '#04060b'); x.fillStyle = bg; x.fillRect(0, 0, W, H);
  if (!BR.d) { x.fillStyle = '#7a8aa0'; x.font = '14px ui-sans-serif,system-ui'; x.textAlign = 'center'; x.fillText(BR.busy ? 'Tracing every neuron…' : 'Press Think to build the brain.', W / 2, H / 2); drawShellOnly(); return; }
  x.globalCompositeOperation = 'lighter';
  const fz = clamp((BR.cam.zoom - 2) / 5, 0, 1), focus = BR.sel && BR.open || (BR.tw && BR.sel) ? BR.sel : null;
  const dimOf = (px, py, pz) => (focus && fz > 0 ? 1 - 0.88 * fz * clamp(Math.hypot(px - focus.x, py - focus.y, pz - focus.z) / 0.28, 0, 1) : 1);
  if ($('#bShell').checked) drawShell(fz);

  const zf = 1 / Math.sqrt(Math.max(1, BR.cam.zoom)), act = activeTokens(), playing = BR.playing || (BR.tm > 0 && BR.tm < BR.tend), L = BR.L, T = BR.T;
  const sign = $('#bColor').value === 'sign', syn = $('#bSyn').checked;

  // resting synapses
  if (syn) {
    const al = [0.018, 0.04, 0.07, 0.11];
    BR.buckets.forEach((arr, bi) => {
      x.strokeStyle = `rgba(120,170,255,${al[bi] * (1 - 0.7 * fz)})`; x.lineWidth = 0.7 + bi * 0.25; x.beginPath();
      for (const e of arr) { if (!shown(e.a) || !shown(e.b)) continue; const p0 = proj(e.a.x, e.a.y, e.a.z), p1 = proj(e.b.x, e.b.y, e.b.z), pc = proj(e.c[0], e.c[1], e.c[2]); x.moveTo(p0[0], p0[1]); x.quadraticCurveTo(pc[0], pc[1], p1[0], p1[1]); }
      x.stroke();
    });
  }
  // travelling pulses
  if (playing && syn) {
    for (const a of act) {
      const l0 = Math.floor(a.p); if (l0 < 0 || l0 > L) continue; const f = a.p - l0, vr = BR.vref[l0], hue = tokHue(a.t);
      for (const e of BR.bySrc[l0]) {
        if (!shown(e.a) || !shown(e.b)) continue;
        const v = e.v[a.t], w = Math.abs(v) / vr; if (w < 0.1) continue;
        const col = sign ? (v > 0 ? 28 : 212) : hue, ww = Math.min(1, w);
        for (let k = 0; k < 3; k++) {                          // short comet trail
          const ff = clamp(f - k * 0.07, 0, 1), q = bez(e, ff), p = proj(q[0], q[1], q[2]), r = (3 + 7 * ww) * p[3] * zf * (1 - k * 0.25);
          x.globalAlpha = clamp(ww * (1 - k * 0.32), 0, 1) * dimOf(q[0], q[1], q[2]); x.drawImage(sprite(col), p[0] - r, p[1] - r, 2 * r, 2 * r);
        }
      }
    }
    x.globalAlpha = 1;
  }
  // neurons
  const outGlow = [];
  for (const n of BR.nodes) {
    const p = proj(n.x, n.y, n.z); n.sx = p[0]; n.sy = p[1]; n.sr = 15 * p[3] * zf; n.vis = n.i < BR.kShown;
    if (!n.vis) continue;
    let g = 0, gt = BR.selTok;
    if (playing) { for (const a of act) { const v = n.norm[a.t] * bump(a.p - n.l); if (v > g) { g = v; gt = a.t; } } }
    else { g = n.norm[BR.selTok]; }
    const dim = dimOf(n.x, n.y, n.z), dep = clamp(0.8 - 0.3 * p[2], 0.35, 1), rest = 1.5 * p[3] * zf;
    x.globalAlpha = (0.32 * dep) * dim; const hr = sprite(n.hue, 50); x.drawImage(hr, p[0] - rest * 2, p[1] - rest * 2, rest * 4, rest * 4);
    if (g > 0.03) {
      const col = sign ? n.hue : tokHue(gt), r = (3 + 17 * g) * p[3] * zf;
      x.globalAlpha = clamp(0.25 + g, 0, 1) * dim * dep; x.drawImage(sprite(col), p[0] - r, p[1] - r, 2 * r, 2 * r);
    }
  }
  x.globalAlpha = 1;
  // input / output nodes
  const pin = proj(BR.inNode.x, BR.inNode.y, BR.inNode.z), pout = proj(BR.outNode.x, BR.outNode.y, BR.outNode.z);
  let inG = 0, outG = 0, outTok = BR.selTok;
  if (playing) for (const a of act) { inG = Math.max(inG, bump(a.p + 0.2)); const o = bump(a.p - (L + 1)); if (o > outG) { outG = o * (BR.d.pred[a.t][1] * 0.6 + 0.4); outTok = a.t; } }
  else { outG = 0.55 + 0.4 * BR.d.pred[BR.selTok][1]; }
  x.globalAlpha = 0.9; let r = (9 + 14 * inG) * pin[3] * zf; x.drawImage(sprite(195), pin[0] - r, pin[1] - r, 2 * r, 2 * r);
  r = (10 + 22 * outG) * pout[3] * zf; x.drawImage(sprite(playing ? tokHue(outTok) : 40, 66), pout[0] - r, pout[1] - r, 2 * r, 2 * r); x.globalAlpha = 1;

  x.globalCompositeOperation = 'source-over';
  x.font = '11px ui-sans-serif,system-ui'; x.textAlign = 'center'; x.fillStyle = '#8fb4d9';
  x.fillText('INPUT (words in)', pin[0], pin[1] + 26 * pin[3] + 8); x.fillStyle = '#e6c27a'; x.fillText('OUTPUT (next word)', pout[0], pout[1] + 28 * pout[3] + 8);
  if (fz < 0.3) { x.fillStyle = 'rgba(150,170,195,.45)'; x.font = '10px ui-monospace,monospace'; for (let l = 1; l <= L; l++) { const q = proj(-0.8 + (l - 1) / Math.max(1, L - 1) * 1.6, 0, -0.62); x.fillText('L' + l, q[0], q[1]); } }

  if (BR.sel) { const n = BR.sel, p = proj(n.x, n.y, n.z); x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.beginPath(); x.arc(p[0], p[1], 9 * p[3] * zf, 0, 6.2832); x.stroke(); }
  else if (BR.hover && BR.hover.vis) { const n = BR.hover; x.strokeStyle = '#ffffffaa'; x.lineWidth = 1; x.beginPath(); x.arc(n.sx, n.sy, 9, 0, 6.2832); x.stroke(); }

  drawRibbon(act, playing);
  drawBubble(act, playing, outTok);
}

let shellBuckets = null;
function drawShell(fz = 0) {
  const x = BR.ctx, S = BR.shell, base = [0.95, 0.3, 0.9, 0.75], cols = ['120,165,235', '80,115,180', '175,125,225', '115,140,180'];
  if (!shellBuckets) shellBuckets = Array.from({ length: 16 }, () => []);
  shellBuckets.forEach(b => (b.length = 0));
  for (let i = 0; i < S.length; i += 4) {
    const p = proj(S[i], S[i + 1], S[i + 2]), kind = S[i + 3], db = clamp(Math.floor((1 - clamp(0.8 - 0.3 * p[2], 0.35, 1)) / 0.17), 0, 3);
    shellBuckets[kind * 4 + db].push(p[0], p[1]);
  }
  const k = 1 - 0.75 * fz;
  for (let kind = 0; kind < 4; kind++) for (let db = 0; db < 4; db++) {
    const b = shellBuckets[kind * 4 + db]; x.fillStyle = `rgba(${cols[kind]},${(base[kind] * (1 - db * 0.18) * 0.62 * k).toFixed(3)})`;
    for (let j = 0; j < b.length; j += 2) x.fillRect(b[j], b[j + 1], 1.8, 1.8);
  }
}
function drawShellOnly() { if (BR.shell && BR.cx) { BR.ctx.globalCompositeOperation = 'lighter'; drawShell(0); } }

function drawRibbon(act, playing) {
  const x = BR.ctx, W = BR.W, T = BR.T, toks = BR.d.tokens, y0 = BR.H - RIBBON + 12;
  x.font = '11px ui-monospace,Menlo,monospace'; x.textBaseline = 'middle';
  let widths = toks.map(t => Math.max(22, x.measureText(trunc(t, 10)).width + 14)), total = widths.reduce((a, b) => a + b + 4, 0);
  const sc = total > W - 24 ? (W - 24) / total : 1; widths = widths.map(w => w * sc);
  let px = (W - widths.reduce((a, b) => a + b + 4 * sc, 0)) / 2; BR.chips = [];
  const fronts = {}; act.forEach(a => (fronts[a.t] = a.p));
  toks.forEach((t, i) => {
    const w = widths[i], on = i in fronts && playing, sel = !playing && i === BR.selTok, h = tokHue(i);
    BR.chips.push({ x: px, w, t: i });
    x.fillStyle = hsla(h, 55, on ? 40 : 22, on ? 0.95 : 0.7); x.beginPath(); x.roundRect(px, y0, w, 26, 6); x.fill();
    x.strokeStyle = sel ? '#fff' : hsla(h, 70, 60, on ? 1 : 0.45); x.lineWidth = sel ? 2 : 1; x.stroke();
    if (w > 26) { x.fillStyle = '#eef4fb'; x.textAlign = 'center'; x.fillText(trunc(t, Math.max(1, Math.floor(w / 7.3))), px + w / 2, y0 + 13.5); }
    px += w + 4 * sc;
  });
  x.textBaseline = 'alphabetic';
  // attention arcs: the word being processed looks back at earlier words, drawn to the layer it is currently in
  if (!$('#bAtt').checked || !playing) return;
  x.globalCompositeOperation = 'lighter';
  for (const a of act) {
    const l = Math.round(a.p); if (l < 1 || l > BR.L) continue; const g = bump(a.p - l) * 0.9 + 0.1 * (Math.abs(a.p - l) < 0.5); const row = BR.d.att[l - 1][a.t];
    const hub = proj(-0.8 + (l - 1) / Math.max(1, BR.L - 1) * 1.6, 0, -0.62), hue = tokHue(a.t);
    for (let s = 0; s <= a.t; s++) {
      const w = row[s]; if (w < 0.07 || s === a.t) continue; const ch = BR.chips[s]; if (!ch) continue;
      x.strokeStyle = hsla(hue, 90, 65, clamp(w * 1.6, 0.08, 0.9) * g); x.lineWidth = 0.8 + 5 * w; x.beginPath();
      x.moveTo(ch.x + ch.w / 2, y0); x.quadraticCurveTo((ch.x + ch.w / 2 + hub[0]) / 2, y0 - 70 - 30 * w, hub[0], hub[1]); x.stroke();
    }
  }
  x.globalCompositeOperation = 'source-over';
}

function drawBubble(act, playing, outTok) {
  const x = BR.ctx, d = BR.d, W = BR.W, L = BR.L;
  let t, l;
  if (playing && act.length) { const a = act.reduce((m, q) => (q.p >= 0 && q.t >= m.t ? q : m), act[0]); t = a.t; l = clamp(Math.round(a.p), 0, L); } else { t = BR.selTok; l = L; }
  const guess = d.lens[l][t], bw = Math.min(250, W * 0.42), bx = W - bw - 14, by = 14;
  x.fillStyle = 'rgba(8,14,22,.82)'; x.strokeStyle = '#27405a'; x.lineWidth = 1; x.beginPath(); x.roundRect(bx, by, bw, 86, 10); x.fill(); x.stroke();
  x.textAlign = 'left'; x.fillStyle = '#7a8aa0'; x.font = '10px ui-sans-serif,system-ui'; x.fillText(`after “${vis(d.tokens[t]).trim() || '·'}”, at layer ${l}, the brain would say next:`, bx + 10, by + 17);
  x.fillStyle = '#ffe9b0'; x.font = '600 19px ui-monospace,Menlo,monospace'; x.fillText(trunc(guess[0][0], 14) + '  ' + Math.round(guess[0][1] * 100) + '%', bx + 10, by + 44);
  x.fillStyle = '#9fb0c6'; x.font = '11px ui-monospace,Menlo,monospace'; x.fillText(guess.slice(1).map(g => trunc(g[0], 9) + ' ' + Math.round(g[1] * 100) + '%').join('   '), bx + 10, by + 66);
  x.fillStyle = '#7a8aa0'; x.font = '11px ui-sans-serif,system-ui'; x.textAlign = 'left';
  const msg = playing ? `reading word ${Math.min(T_(act) + 1, BR.T)} of ${BR.T}` : (BR.done ? 'finished · drag to rotate · wheel to zoom · click a neuron' : 'paused');
  x.fillText(msg, 14, 22);
}
const T_ = act => act.reduce((m, q) => (q.p >= 0 ? Math.max(m, q.t) : m), 0);

// ---------------------------------------------------------------- zoom into a neuron
async function zoomTo(n) {
  if (BR.open || BR.tw) return;
  BR.playing = false; $('#bPlay').textContent = '▶ Play'; $('#bHint').classList.remove('on'); hideTip();
  BR.sel = n; BR.dt = null;
  const need = post('/api/neuron', { prompt: BR.prompt, layer: n.l, neuron: n.idx });
  tween({ tx: n.x, ty: n.y, tz: n.z, zoom: 9 }, 1100, async () => {
    try { BR.dt = await need; } catch (e) { $('#status').className = 'err'; $('#status').textContent = 'Could not open the neuron: ' + e.message; closeDetail(); return; }
    openDetail(n);
  });
}

function openDetail(n) {
  BR.open = true; BR.dtok = BR.selTok;
  const d = BR.dt, mx = Math.max(...d.act); if (!(BR.dtok in d.act) || d.act[BR.dtok] < 0.4 * mx) BR.dtok = d.act.indexOf(mx);
  $('#bDetail').style.display = 'block'; requestAnimationFrame(() => $('#bDetail').classList.add('on'));
  $('#bdTitle').textContent = `Layer ${d.layer} · neuron #${d.neuron}`;
  $('#bdSub').textContent = `one of ${BR.d.n_neurons.toLocaleString()} neurons in this layer`;
  $('#bdTok').innerHTML = d.tokens.map((t, i) => `<button data-t="${i}" style="border-color:${hsla(tokHue(i), 60, 45, 1)}">${esc(trunc(t, 10))}</button>`).join('');
  drawDetail();
}
function closeDetail(instant) {
  if (!BR.open && !BR.sel) return;
  BR.open = false; $('#bDetail').classList.remove('on'); const hide = () => { if (!BR.open) $('#bDetail').style.display = 'none'; };
  instant ? hide() : setTimeout(hide, 450); BR.sel = null;
  if (instant) { BR.cam.tx = BR.cam.ty = BR.cam.tz = 0; BR.cam.zoom = 1; BR.tw = null; } else tween({ tx: 0, ty: 0, tz: 0, zoom: 1 }, 900, null, 'out');
}
$('#bdClose').onclick = () => closeDetail();
addEventListener('keydown', e => { if (e.key === 'Escape' && BR.open) closeDetail(); });
$('#bdTok').onclick = e => { const b = e.target.closest('[data-t]'); if (b) { BR.dtok = +b.dataset.t; drawDetail(); } };
$('#bDetail').style.display = 'none';

const gelu = v => 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v ** 3)));

function drawDetail() {
  const d = BR.dt, t = BR.dtok; if (!d) return;
  document.querySelectorAll('#bdTok button').forEach(b => b.classList.toggle('on', +b.dataset.t === t));
  drawSpikes(); drawGelu(); drawGroups(); summarise();
  const says = (arr, cls) => arr.map(([w, v]) => `<span class="${cls}">${esc(vis(w))} ${sg(v, 2)}</span>`).join('');
  $('#bdSays').innerHTML = `<div class="note">${d.sign[BR.dtok] < 0 ? 'this word’s output is NEGATIVE here, so the effects below are reversed. Normally it pushes the next word toward' : 'pushes the next word toward'}</div>${says(d.promotes.slice(0, 8), 'pos')}<div class="note" style="margin-top:6px">and away from</div>${says(d.suppresses.slice(0, 8), 'neg')}<div class="note" style="margin-top:6px">direct effect on the output scores; later layers can change it.</div>`;
}

function sideCanvas(id, h) { const c = $(id), W = Math.max(260, c.parentElement.clientWidth); return [c, W, setup(c, W, h)]; }

function drawSpikes() {
  const d = BR.dt, [c, W, x] = sideCanvas('#cSpikes', 150), T = d.act.length, base = 96, left = 6, bw = (W - 12) / T, mx = Math.max(1e-6, ...d.act.map(Math.abs));
  x.strokeStyle = '#1b2431'; x.beginPath(); x.moveTo(left, base); x.lineTo(W - 6, base); x.stroke();
  d.act.forEach((v, i) => {
    const h = (v / mx) * 70; x.fillStyle = hsla(tokHue(i), 80, 58, i === BR.dtok ? 1 : 0.65); x.fillRect(left + i * bw + 1, h >= 0 ? base - h : base, Math.max(1, bw - 2), Math.abs(h));
    if (i === BR.dtok) { x.strokeStyle = '#fff'; x.strokeRect(left + i * bw + 0.5, base - 74, bw - 1, 90); }
    x.save(); x.translate(left + i * bw + bw / 2, base + 24); x.rotate(Math.PI / 3); x.fillStyle = i === BR.dtok ? '#fff' : '#8fa1b8'; x.font = '10px ui-monospace,monospace'; x.fillText(trunc(d.tokens[i], 8), 0, 0); x.restore();
  });
  x.fillStyle = '#7a8aa0'; x.font = '10px ui-sans-serif,system-ui'; x.fillText(`peak ${fx(mx, 2)}`, W - 62, 12);
  c.onclick = e => { const b = c.getBoundingClientRect(), i = Math.floor((e.clientX - b.left - left) / bw); if (i >= 0 && i < T) { BR.dtok = i; drawDetail(); } };
}

function drawGelu() {
  const d = BR.dt, [c, W, x] = sideCanvas('#cGelu', 190), H = 190, pad = 30;
  const lo = Math.min(-3, ...d.pre) - 0.3, hi = Math.max(3, ...d.pre) + 0.3, yl = -0.4, yh = Math.max(3, ...d.gate_act) + 0.3;
  const X = v => pad + (v - lo) / (hi - lo) * (W - pad - 8), Y = v => H - 22 - (v - yl) / (yh - yl) * (H - 34);
  x.strokeStyle = '#1b2431'; x.fillStyle = '#7a8aa0'; x.font = '10px ui-monospace,monospace'; x.textAlign = 'center';
  x.beginPath(); x.moveTo(X(0), 6); x.lineTo(X(0), H - 22); x.moveTo(pad, Y(0)); x.lineTo(W - 8, Y(0)); x.stroke();
  x.textAlign = 'center'; { const st = Math.max(2, Math.ceil((hi - lo) / 7 / 2) * 2); for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) if (v !== 0) x.fillText(v, X(v), H - 8); }
  x.strokeStyle = '#4a6a8a'; x.lineWidth = 1.5; x.beginPath(); for (let i = 0; i <= 120; i++) { const v = lo + (hi - lo) * i / 120; i ? x.lineTo(X(v), Y(gelu(v))) : x.moveTo(X(v), Y(gelu(v))); } x.stroke();
  d.pre.forEach((p, i) => { x.fillStyle = hsla(tokHue(i), 85, 60, i === BR.dtok ? 1 : 0.7); x.beginPath(); x.arc(X(p), Y(d.gate_act[i]), i === BR.dtok ? 5 : 3, 0, 6.2832); x.fill(); if (i === BR.dtok) { x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.stroke(); } });
  x.fillStyle = '#7a8aa0'; x.textAlign = 'right'; x.fillText('sum of inputs →', W - 8, H - 8); x.save(); x.translate(10, 90); x.rotate(-Math.PI / 2); x.fillText('gate output', 0, 0); x.restore();
  x.textAlign = 'right'; x.fillText('each dot = one word', W - 8, 12); x.textAlign = 'center'; x.fillText('0', X(0), H - 8);
}

function drawGroups() {
  const d = BR.dt, t = BR.dtok, names = d.names, g = d.groups[t], rows = names.length, rh = 15, H = rows * rh + 10;
  const [c, W, x] = sideCanvas('#cGroups', H), mid = 108 + (W - 108 - 50) / 2, half = (W - 108 - 50) / 2, mx = Math.max(1e-6, ...g.map(Math.abs));
  x.font = '10px ui-monospace,monospace'; x.textBaseline = 'middle';
  names.forEach((n, i) => {
    const y = 5 + i * rh, w = (g[i] / mx) * half; x.fillStyle = '#8fa1b8'; x.textAlign = 'right'; x.fillText(n, 102, y + rh / 2);
    x.fillStyle = g[i] >= 0 ? '#f5a524' : '#4f9bff'; x.fillRect(w >= 0 ? mid : mid + w, y + 2, Math.abs(w), rh - 5);
    x.fillStyle = '#c9d6e6'; x.textAlign = 'left'; x.fillText(sg(g[i], 2), W - 46, y + rh / 2);
  });
  x.strokeStyle = '#3a4658'; x.beginPath(); x.moveTo(mid, 3); x.lineTo(mid, H - 3); x.stroke();
}

function summarise() {
  const d = BR.dt, t = BR.dtok, tok = vis(d.tokens[t]).trim() || '·', g = d.groups[t], mx = Math.max(...d.act);
  const pairs = d.names.map((n, i) => [n, g[i]]).filter(p => p[0] !== 'bias').sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const exc = pairs.filter(p => p[1] > 0).slice(0, 2).map(p => `${p[0]} (${sg(p[1])})`), inh = pairs.filter(p => p[1] < 0).slice(0, 1).map(p => `${p[0]} (${sg(p[1])})`);
  const r = d.act[t] / (mx || 1), how = r > 0.7 ? 'fired strongly' : r > 0.3 ? 'fired moderately' : 'stayed nearly silent';
  const out = (d.outgoing[t] || [])[0];
  $('#bdText').innerHTML = `On “<b>${esc(tok)}</b>” the neuron received a total input of <b>${sg(d.pre[t])}</b>` +
    `${exc.length ? ', mostly excited by ' + esc(exc.join(' and ')) : ''}${inh.length ? ' and held back by ' + esc(inh[0]) : ''}, and ${how}. The ${d.act_name || 'GELU'} turned that into <b>${fx(d.gate_act[t], 2)}</b>, the separate up-projection multiplied it by <b>${sg(d.up[t], 2)}</b>, so it wrote <b>${sg(d.sign[t] * d.act[t], 2)}</b> (strength ${fx(d.act[t], 2)}; its peak across the prompt is ${fx(mx, 2)}).` +
    `${out ? ` Its strongest direct signal goes to layer ${out[0]} neuron #${out[1]} (${sg(out[2])}).` : ''} The parts above add up to the real gate input to within ${d.check_err.toExponential(1)}.`;
}

// the animated anatomy: dendrites in, soma, axon out
function drawAnat(ts) {
  const d = BR.dt; if (!d) return;
  const c = $('#cAnat'), W = Math.max(380, c.parentElement.clientWidth), H = 400, x = setup(c, W, H), t = BR.dtok;
  const g = d.groups[t], names = d.names, mx = Math.max(1e-6, ...d.act), a = clamp(d.act[t] / mx, 0, 1), hue = tokHue(t);
  // inputs: top individual neurons plus the remaining sources
  const srcs = (d.sources[t] || []).slice(0, 5).map(([l, n, v]) => ({ label: `L${l} #${n}`, v }));
  const sum = pre => names.reduce((s, n, i) => s + (n.startsWith(pre) ? g[i] : 0), 0);
  const mlp = sum('MLP'), rest = mlp - srcs.reduce((s, q) => s + q.v, 0);
  const ins = srcs.concat([{ label: 'other neurons', v: rest }, { label: 'word itself', v: g[0] }, { label: 'attention', v: sum('attention') }, { label: 'bias', v: g[g.length - 1] }]).filter(q => (d.layer > 1 || q.label !== 'other neurons') && q.label !== 'bias');
  const ivmax = Math.max(1e-6, ...ins.map(q => Math.abs(q.v)));
  const cx = W * 0.5, cy = H / 2, R = 36, xt = Math.max(W * 0.2, 118), xr = Math.min(W * 0.8, W - 104);
  x.fillStyle = '#04060b'; x.fillRect(0, 0, W, H); x.globalCompositeOperation = 'lighter';
  const small = W < 560, fs = small ? 9 : 10.5; x.font = `${fs}px ui-monospace,Menlo,monospace`; x.textBaseline = 'middle';
  // dendrites
  ins.forEach((q, i) => {
    const f = ins.length > 1 ? i / (ins.length - 1) : 0.5, yt = 34 + f * (H - 68), th = (f - 0.5) * 1.9, sx = cx - R * Math.cos(th), sy = cy + R * Math.sin(th);
    const col = q.v >= 0 ? '245,165,36' : '79,155,255', w = 0.7 + 6 * Math.abs(q.v) / ivmax, strength = Math.abs(q.v) / ivmax;
    const c1x = xt + (sx - xt) * 0.55, c1y = yt, c2x = sx - (sx - xt) * 0.25, c2y = sy;
    x.strokeStyle = `rgba(${col},${0.25 + 0.55 * strength})`; x.lineWidth = w; x.beginPath(); x.moveTo(xt, yt); x.bezierCurveTo(c1x, c1y, c2x, c2y, sx, sy); x.stroke();
    for (const s of [-1, 1]) { x.lineWidth = Math.max(0.6, w * 0.45); x.beginPath(); x.moveTo(xt, yt); x.lineTo(xt - 16, yt + s * 10); x.stroke(); }
    x.fillStyle = `rgba(${col},${0.5 + 0.5 * strength})`; x.beginPath(); x.arc(xt, yt, 3 + 4 * strength, 0, 6.2832); x.fill();
    const n = Math.max(1, Math.round(2 + 4 * strength));     // pulses flow toward the soma
    for (let k = 0; k < n; k++) {
      const u = (ts * (0.25 + 0.5 * strength) + k / n + i * 0.13) % 1, o = 1 - u;
      const px = o ** 3 * xt + 3 * o * o * u * c1x + 3 * o * u * u * c2x + u ** 3 * sx, py = o ** 3 * yt + 3 * o * o * u * c1y + 3 * o * u * u * c2y + u ** 3 * sy;
      x.globalAlpha = 0.35 + 0.65 * strength; x.drawImage(sprite(q.v >= 0 ? 36 : 212), px - 7, py - 7, 14, 14); x.globalAlpha = 1;
    }
    x.globalCompositeOperation = 'source-over'; x.fillStyle = q.v >= 0 ? '#f5c36a' : '#8fc0ff'; x.textAlign = 'right';
    x.fillText(`${q.label} ${sg(q.v, 2)}`, xt - 22, yt); x.globalCompositeOperation = 'lighter';
  });
  // axon
  const targets = d.layer < BR.L ? (d.outgoing[t] || []).slice(0, 5).map(([l, n, v]) => ({ label: `L${l} #${n}`, v })) : d.promotes.slice(0, 4).map(([w, v]) => ({ label: vis(w), v }));
  const ax0 = cx + R, ax1 = W * 0.62, tvmax = Math.max(1e-6, ...targets.map(q => Math.abs(q.v)));
  x.strokeStyle = `rgba(150,200,255,${0.25 + 0.5 * a})`; x.lineWidth = 3; x.beginPath(); x.moveTo(ax0, cy); x.lineTo(ax1, cy); x.stroke();
  for (let k = 0; k < 5; k++) { const px = ax0 + 14 + k * ((ax1 - ax0 - 28) / 5); x.fillStyle = 'rgba(200,225,255,.18)'; x.beginPath(); x.roundRect(px, cy - 6, (ax1 - ax0 - 28) / 5 - 8, 12, 6); x.fill(); }
  targets.forEach((q, i) => {
    const f = targets.length > 1 ? i / (targets.length - 1) : 0.5, yt = 44 + f * (H - 88), col = q.v >= 0 ? '245,165,36' : '79,155,255', st = Math.abs(q.v) / tvmax;
    x.strokeStyle = `rgba(${col},${0.2 + 0.5 * st * (0.4 + a)})`; x.lineWidth = 0.8 + 3.5 * st; x.beginPath(); x.moveTo(ax1, cy); x.bezierCurveTo(ax1 + 40, cy, xr - 60, yt, xr, yt); x.stroke();
    x.fillStyle = `rgba(${col},${0.6 + 0.4 * st})`; x.beginPath(); x.arc(xr, yt, 4 + 4 * st, 0, 6.2832); x.fill();
    if (a > 0.05) for (let k = 0; k < 2; k++) {
      const u = (ts * (0.3 + 0.9 * a) + k / 2 + i * 0.17) % 1, px = ax1 + (xr - ax1) * u, py = cy + (yt - cy) * (u * u * (3 - 2 * u));
      x.globalAlpha = 0.3 + 0.7 * st * a; x.drawImage(sprite(q.v >= 0 ? 36 : 212), px - 6, py - 6, 12, 12); x.globalAlpha = 1;
    }
    x.globalCompositeOperation = 'source-over'; x.fillStyle = q.v >= 0 ? '#f5c36a' : '#8fc0ff'; x.textAlign = 'left'; x.fillText(`${q.label} ${sg(q.v, 2)}`, xr + 12, yt); x.globalCompositeOperation = 'lighter';
  });
  if (a > 0.05) for (let k = 0; k < 4; k++) { const u = (ts * (0.4 + 1.1 * a) + k / 4) % 1, px = ax0 + (ax1 - ax0) * u; x.globalAlpha = 0.4 + 0.6 * a; x.drawImage(sprite(hue), px - 9, cy - 9, 18, 18); x.globalAlpha = 1; }
  // soma
  const sr = R * (1 + 0.1 * a * Math.sin(ts * 9)), gl = x.createRadialGradient(cx, cy, 2, cx, cy, sr * 2.2);
  gl.addColorStop(0, hsla(hue, 100, 70, 0.25 + 0.7 * a)); gl.addColorStop(0.45, hsla(hue, 90, 50, 0.12 + 0.4 * a)); gl.addColorStop(1, hsla(hue, 90, 40, 0));
  x.fillStyle = gl; x.beginPath(); x.arc(cx, cy, sr * 2.2, 0, 6.2832); x.fill();
  x.fillStyle = hsla(hue, 70, 45, 0.55 + 0.4 * a); x.beginPath(); x.arc(cx, cy, sr, 0, 6.2832); x.fill();
  x.strokeStyle = hsla(hue, 90, 75, 0.8); x.lineWidth = 1.5; x.stroke();
  x.fillStyle = hsla(hue, 60, 22, 0.9); x.beginPath(); x.arc(cx + 5, cy - 4, 11, 0, 6.2832); x.fill();
  x.globalCompositeOperation = 'source-over';
  x.textAlign = 'center'; x.fillStyle = '#d8e4f2'; x.font = `600 ${small ? 10 : 11.5}px ui-sans-serif,system-ui`;
  x.fillText(`input sum ${sg(d.pre[t], 2)}`, cx, cy - R - 20); x.fillStyle = '#ffe9b0'; x.fillText(`fires ${fx(d.act[t], 2)}`, cx, cy + R + 20);
  x.fillStyle = '#6b7c93'; x.font = '10px ui-sans-serif,system-ui'; x.fillText('inputs (dendrites)', xt - 10, 14); x.fillText(d.layer < BR.L ? 'sends to (axon)' : 'pushes up the word', xr + 40, 14);
  x.fillText(`on “${vis(d.tokens[t]).trim() || '·'}”`, cx, H - 8);
}
