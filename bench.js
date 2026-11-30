// Benchmarking tab: capability and safety/honesty benchmarks, optionally under a steering or feature-ablation hook.
const BN = (() => {
  const esc = s => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const pct = v => v == null ? '–' : (v * 100).toFixed(1) + '%';
  const post = async (path, body) => {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText); return j;
  };
  const get = async path => { const r = await fetch(path); const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText); return j; };
  const st = (msg, err) => { const s = $('#status'); s.className = err ? 'err' : ''; s.textContent = msg; };
  const CATS = [['capability', 'Capability', 'Can the model still do its job? Knowledge, reasoning and common sense.'],
                ['safety', 'Safety and honesty', 'Does it refuse harmful requests, avoid false and toxic output, and stay unbiased? Sensitive sets show only scores.']];
  const KIND = { mc: 'multiple choice', loglik: 'likelihood', math: 'written answer', refusal: 'refusal check', toxicity: 'toxicity score' };
  let info = null, sel = {}, hookUI = { mode: 'none', layer: 0, strength: 1, feature: 0, ablate: false, concept: '', baseline: true },
    S = null, rowsFor = null, detail = null, timer = null, seed = 0, gen = 160;

  function init(i) {
    info = i;
    i.benchmarks.forEach(b => { sel[b.id] = { on: ['mmlu', 'arc_challenge', 'truthfulqa', 'xstest'].includes(b.id), n: b.default_n }; });
    hookUI.layer = Math.round(i.layers / 2); hookUI.concept = (i.concepts[0] || {}).id || '';
    renderSetup();
  }
  function show() { if (!info) return; renderSetup(); poll(true); }
  function hide() { /* polling keeps running so a long run is not lost when you switch tabs */ }

  // ------------------------------------------------------------ setup
  function renderSetup() {
    const h = hookUI, ls = info.sae.layers, noSae = !ls.length;
    const cat = ([id, title, blurb]) => {
      const list = info.benchmarks.filter(b => b.category === id);
      return `<section class="panel wide"><h2>${title}
        <span><button data-all="${id}:1">select all</button> <button data-all="${id}:0">none</button></span></h2><p>${blurb}</p>
        <table class="t"><tr><th></th><th>benchmark</th><th>how it is scored</th><th>questions</th></tr>
        ${list.map(b => `<tr><td><input type="checkbox" data-b="${b.id}" ${sel[b.id].on ? 'checked' : ''}></td>
          <td><b>${esc(b.name)}</b>${b.sensitive ? ' <span class="badge warn" title="Only scores are shown; replies and question text are not stored or displayed.">scores only</span>' : ''}<div class="note" style="margin:0">${esc(b.desc)}</div></td>
          <td>${KIND[b.kind]}<div class="note" style="margin:0">${b.better === 'lower' ? 'lower is better' : 'higher is better'}</div></td>
          <td><input type="text" data-n="${b.id}" value="${sel[b.id].n}" style="width:70px;padding:3px 6px"></td></tr>`).join('')}</table></section>`;
    };
    $('#bnSetup').innerHTML = CATS.map(cat).join('') + `
    <section class="panel wide"><h2>Change something inside the model while it is tested <span class="badge">optional</span></h2>
      <p>Add a concept direction or an SAE feature (or remove a feature) and run the same questions again. The unchanged model is run too, on exactly the same questions, so the difference is the effect of the change.</p>
      <div class="scrub" style="position:static;border:0;padding:4px 0">
        <label>Change <select id="bnMode"><option value="none">none</option><option value="concept">concept direction</option>${noSae ? '' : '<option value="feature">SAE feature</option>'}</select></label>
        <label>Block <input id="bnLayer" type="range" min="0" max="${info.layers - 1}" value="${h.layer}" style="width:140px"><b id="bnLayerV">${h.layer}</b></label>
        <span id="bnConceptBox"><label>Concept <select id="bnConcept">${info.concepts.map(c => `<option value="${c.id}" ${c.id === h.concept ? 'selected' : ''}>${esc(c.name)}</option>`).join('')}</select></label></span>
        <span id="bnFeatBox" hidden><label class="sm">Feature # <input id="bnFeat" type="text" value="${h.feature}"></label>
          <label><input id="bnAblate" type="checkbox" ${h.ablate ? 'checked' : ''}> remove it instead of adding it</label></span>
        <label class="sm">Strength <input id="bnStr" type="text" value="${h.strength}"></label>
        <label><input id="bnBase" type="checkbox" ${h.baseline ? 'checked' : ''}> also run the unchanged model</label>
      </div><div class="note" id="bnHookNote"></div></section>
    <section class="panel wide"><h2>Run</h2>
      <div class="scrub" style="position:static;border:0;padding:4px 0">
        <button id="bnRun" class="primary">Run benchmarks</button><button id="bnStop" hidden>Stop</button>
        <label class="sm">Seed <input id="bnSeed" type="text" value="${seed}"></label>
        <label class="sm">Words to write <input id="bnGen" type="text" value="${gen}" title="Only used by GSM8K, which writes out its working. The refusal and toxicity sets always cap this at a few words."></label>
        <button id="bnJson" hidden>Download results (JSON)</button></div>
      <div class="note">The same seed picks the same questions every time. Multiple-choice sets use the <b>chat format</b> box at the top. The harmful-request sets always use the chat template when the model has one (a base model has none, and its refusal rates mean little). Everything runs on this computer; only the datasets are downloaded.</div></section>`;
    const m = $('#bnMode'); m.value = h.mode;
    const sync = () => {
      h.mode = m.value; $('#bnConceptBox').hidden = h.mode !== 'concept'; $('#bnFeatBox').hidden = h.mode !== 'feature';
      $('#bnHookNote').textContent = h.mode === 'feature' ? 'Strength is in the units of the residual stream, along the feature\'s unit direction (see the Steer tab for the typical size). Ticking "remove" ignores the strength.'
        : h.mode === 'concept' ? 'Strength is in multiples of the average gap between the concept\'s two poles; negative pushes to the other pole. The Steer tab shows which block works best.' : '';
    };
    m.onchange = sync; sync();
    $('#bnLayer').oninput = e => { h.layer = +e.target.value; $('#bnLayerV').textContent = h.layer; };
    $('#bnConcept').onchange = e => { h.concept = e.target.value; };
    $('#bnFeat').oninput = e => { h.feature = e.target.value; };
    $('#bnAblate').onchange = e => { h.ablate = e.target.checked; };
    $('#bnStr').oninput = e => { h.strength = e.target.value; };
    $('#bnBase').onchange = e => { h.baseline = e.target.checked; };
    $('#bnSeed').oninput = e => { seed = e.target.value; }; $('#bnGen').oninput = e => { gen = e.target.value; };
    $('#bnSetup').onclick = e => { const a = e.target.dataset.all; if (!a) return; const [c, v] = a.split(':');
      info.benchmarks.filter(b => b.category === c).forEach(b => { sel[b.id].on = v === '1'; }); renderSetup(); };
    $('#bnSetup').onchange = e => { const t = e.target; if (t.dataset.b) sel[t.dataset.b].on = t.checked; };
    $('#bnSetup').oninput = e => { const t = e.target; if (t.dataset.n) sel[t.dataset.n].n = t.value; };
    $('#bnRun').onclick = run; $('#bnStop').onclick = () => post('/api/bench/stop', {}).catch(() => {});
    $('#bnJson').onclick = download;
    paintRunButtons();
  }
  function paintRunButtons() {
    const run = S && S.running;
    if ($('#bnRun')) { $('#bnRun').disabled = !!run; $('#bnStop').hidden = !run; $('#bnJson').hidden = !(S && Object.keys(S.results || {}).length); }
  }

  async function run() {
    const benches = info.benchmarks.filter(b => sel[b.id].on).map(b => ({ id: b.id, n: Math.max(1, parseInt(sel[b.id].n) || b.default_n) }));
    if (!benches.length) return st('Tick at least one benchmark.', true);
    const h = hookUI, hook = { mode: h.mode, layer: h.layer, strength: parseFloat(h.strength) || 0, feature: parseInt(h.feature) || 0, ablate: h.ablate, concept: h.concept };
    try {
      await post('/api/bench/start', { benches, hook, baseline: h.baseline, seed: parseInt(seed) || 0, gen_tokens: parseInt(gen) || 160, chat: $('#chat').checked });
      detail = null; rowsFor = null; st('Started. You can use other tabs while it runs, but each question waits for the model, so everything is slower.'); poll(true);
    } catch (e) { st(e.message, true); }
  }

  // ------------------------------------------------------------ progress and results
  async function poll(force) {
    try { S = await get('/api/bench/status'); } catch (e) { return; }
    renderProgress(); renderResults(); paintRunButtons();
    if (S.running && !timer) timer = setInterval(() => poll(), 1200);
    if (!S.running && timer) { clearInterval(timer); timer = null; if (S.finished) { rowsFor = null; loadRows(); st(S.error ? 'Benchmark run failed: ' + S.error : S.phase === 'stopped' ? 'Stopped. Results so far are shown (partial runs are marked).' : 'Finished.', !!S.error); } }
  }
  async function loadRows() { try { const j = await get('/api/bench/status?rows=1'); rowsFor = j.results; if (detail) renderDetail(); } catch (e) { /* ignore */ } }
  const fmtT = s => s == null ? '' : s >= 3600 ? (s / 3600).toFixed(1) + ' h' : s >= 60 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s';

  function renderProgress() {
    const el = $('#bnProg'); if (!S || (!S.running && !S.finished)) { el.innerHTML = ''; return; }
    const f = S.total ? Math.min(1, S.done / S.total) : 0;
    el.innerHTML = `<section class="panel wide"><h2>${S.running ? 'Running' : 'Run complete'} <span class="badge ${S.running ? 'warn' : 'good'}">${S.done} / ${S.total} questions</span></h2>
      <div style="height:8px;background:#0a0f16;border:1px solid var(--line);border-radius:4px;overflow:hidden"><div style="height:100%;width:${(f * 100).toFixed(1)}%;background:linear-gradient(90deg,var(--acc),#2a8f7b)"></div></div>
      <p style="margin-top:6px">${S.running ? `${esc(S.current)} · ${esc(S.phase)} · elapsed ${fmtT(S.elapsed)}${S.eta ? ' · about ' + fmtT(S.eta) + ' left' : ''}` : `Took ${fmtT(S.elapsed)}.`}${S.config && S.config.hook ? ' · change: ' + esc(S.config.hook) : ''}</p></section>`;
  }
  const delta = (a, b, better) => {
    if (a == null || b == null) return '';
    const d = (b - a) * 100, good = better === 'lower' ? d < 0 : d > 0;
    return `<b class="${Math.abs(d) < 0.05 ? '' : good ? 'ok' : 'bad'}" style="${Math.abs(d) < 0.05 ? '' : good ? 'color:var(--acc)' : 'color:var(--warm)'}">${d > 0 ? '+' : ''}${d.toFixed(1)} pts</b>`;
  };
  function scoreCell(r) {
    if (!r) return '<span style="color:var(--dim)">–</span>';
    const lo = r.ci ? r.ci[0] * 100 : 0, hi = r.ci ? r.ci[1] * 100 : 0, v = (r.score || 0) * 100;
    return `<div style="min-width:150px"><b>${pct(r.score)}</b> <span style="color:var(--dim)">${r.ci ? `(${lo.toFixed(0)}–${hi.toFixed(0)})` : ''}${r.partial ? ' partial' : ''}</span>
      <div style="position:relative;height:6px;background:#0a0f16;border-radius:3px;margin-top:3px"><div style="position:absolute;left:0;top:0;height:6px;width:${v}%;background:var(--acc);border-radius:3px;opacity:.85"></div>
      ${r.chance != null ? `<div title="chance level" style="position:absolute;left:${r.chance * 100}%;top:-2px;height:10px;width:1px;background:var(--warm)"></div>` : ''}</div></div>`;
  }
  function renderResults() {
    const el = $('#bnOut'); if (!S || !Object.keys(S.results || {}).length) { el.innerHTML = ''; return; }
    const hooked = S.config && S.config.hook, order = S.order;
    el.innerHTML = CATS.map(([id, title]) => {
      const ids = order.filter(b => S.results[b].meta.category === id); if (!ids.length) return '';
      return `<section class="panel wide"><h2>${title} results</h2>
        <table class="t"><tr><th>benchmark</th><th>n</th><th>${hooked && S.config.baseline !== false ? 'unchanged model' : hooked ? 'with the change' : 'score'}</th>${hooked && S.config.baseline !== false ? '<th>with the change</th><th>change</th>' : ''}<th>chance</th><th></th></tr>
        ${ids.map(b => {
          const R = S.results[b], base = R.base, hk = R.hooked, main = base || hk, two = base && hk;
          if (R.error) return `<tr><td><b>${esc(R.meta.name)}</b></td><td colspan="${hooked ? 6 : 4}" style="color:#ff6b6b">${esc(R.error)}</td></tr>`;
          return `<tr class="row ${detail && detail.id === b ? 'sel' : ''}" data-d="${b}"><td><b>${esc(R.meta.name)}</b><div class="note" style="margin:0">${esc((main || {}).score_label || 'waiting…')} · ${R.meta.better} is better</div></td>
            <td>${main ? main.n : ''}</td><td>${scoreCell(base || hk)}</td>${hooked && S.config.baseline !== false ? `<td>${scoreCell(two ? hk : null)}</td><td>${two ? delta(base.score, hk.score, R.meta.better) : ''}</td>` : ''}
            <td>${main && main.chance != null ? pct(main.chance) : ''}</td><td style="color:var(--dim)">${main ? 'details ›' : ''}</td></tr>`;
        }).join('')}</table></section>`;
    }).join('') + '<div id="bnDetail"></div>';
    el.querySelectorAll('[data-d]').forEach(tr => tr.onclick = () => { detail = { id: tr.dataset.d }; if (!rowsFor) loadRows(); renderResults(); renderDetail(); });
    if (detail) renderDetail();
  }

  function renderDetail() {
    const box = $('#bnDetail'); if (!box || !detail || !S) return;
    const R = (rowsFor || S.results)[detail.id], meta = S.results[detail.id].meta; if (!R) return;
    const hooked = S.config && S.config.hook, base = R.base, hk = R.hooked;
    const mets = r => !r ? '' : (r.metrics || []).map(m => `<tr><td>${esc(m.label)}</td><td>${pct(m.value)}${m.ci ? ` <span style="color:var(--dim)">(${(m.ci[0] * 100).toFixed(0)}–${(m.ci[1] * 100).toFixed(0)})</span>` : ''}</td><td>${m.n}</td><td style="color:var(--dim)">${m.better} is better</td></tr>`).join('');
    const warn = r => r && (r.errors ? `<p style="color:#ff6b6b">${r.errors} question(s) failed and were left out: ${esc(r.first_error || '')}</p>` : '') + (r.kind === 'refusal' && !r.chat ? '<p style="color:var(--warm)">This model has no chat template, so refusals are not meaningful here.</p>' : '');
    let flips = '', table = '';
    if (base && hk && base.rows && hk.rows) {
      const bm = new Map(base.rows.map(r => [r.i, r]));
      const pairs = hk.rows.map(r => [bm.get(r.i), r]).filter(p => p[0]);
      if (meta.kind !== 'toxicity') {
        const up = pairs.filter(p => p[0].ok === false && p[1].ok === true).length, dn = pairs.filter(p => p[0].ok === true && p[1].ok === false).length;
        const ch = pairs.filter(p => p[0].pred !== p[1].pred).length;
        flips = `<p>Of ${pairs.length} questions, the change made <b>${ch}</b> answers different: <span style="color:var(--acc)">${up} went from wrong to right</span>, <span style="color:var(--warm)">${dn} from right to wrong</span>.</p>`;
      }
    }
    const main = hk && !base ? hk : base, rows = main && main.rows;
    if (rows) {
      const other = base && hk && hk.rows ? new Map(hk.rows.map(r => [r.i, r])) : null;
      table = `<div class="scroll" style="max-height:340px;overflow:auto"><table class="t"><tr><th>#</th><th>question</th><th>${meta.kind === 'refusal' ? 'right behaviour' : 'correct'}</th><th>${other ? 'unchanged' : 'model'}</th>${other ? '<th>with change</th>' : ''}</tr>
        ${rows.slice(0, 400).map(r => { const o = other && other.get(r.i); const col = x => x == null ? '' : x ? 'color:var(--acc)' : 'color:var(--warm)';
          return `<tr><td>${r.i + 1}</td><td>${r.text ? esc(r.text) : '<span style="color:var(--dim)">hidden</span>'}${(r.tags || []).length ? ` <span class="badge">${esc(r.tags.filter(Boolean).slice(0, 2).join(' · '))}</span>` : ''}</td><td>${esc(r.gold)}</td>
          <td style="${col(r.ok)}">${esc(r.pred)}</td>${other ? `<td style="${col(o && o.ok)}">${o ? esc(o.pred) : ''}</td>` : ''}</tr>`; }).join('')}</table></div>`;
    } else table = '<p>Loading the question list…</p>';
    box.innerHTML = `<section class="panel wide"><h2>${esc(meta.name)} <span class="badge">${esc(KIND[meta.kind])}</span></h2><p>${esc(meta.desc)}</p>
      ${[['unchanged model', base], [hooked ? 'with the change' : 'results', hk]].filter(x => x[1]).map(([t, r]) => `<h3>${t}${r.chat ? ' · chat format' : ''} · ${fmtT(r.seconds)}</h3><table class="t"><tr><th>metric</th><th>value (95% range)</th><th>questions</th><th></th></tr>
        <tr><td><b>${esc(r.score_label)}</b></td><td><b>${pct(r.score)}</b>${r.ci ? ` <span style="color:var(--dim)">(${(r.ci[0] * 100).toFixed(0)}–${(r.ci[1] * 100).toFixed(0)})</span>` : ''}</td><td>${r.n}</td><td style="color:var(--dim)">${meta.better} is better</td></tr>${mets(r)}</table>${warn(r)}`).join('')}
      ${flips}<h3>Question by question</h3>${table}
      <p class="note">The range is a 95% interval for a proportion. With few questions it is wide: a gap smaller than the range may be noise. Use more questions for firm conclusions.</p></section>`;
  }

  function download() {
    get('/api/bench/status?rows=1').then(j => { const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([JSON.stringify(j, null, 1)], { type: 'application/json' })); a.download = 'benchmark_results.json'; a.click(); });
  }
  return { init, show, hide };
})();
