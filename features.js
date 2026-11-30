// Features (SAE) and Steer tabs.
const FX = (() => {
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const api = async (path, body) => {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json(); if (!r.ok) throw new Error(j.detail || r.statusText); return j;
  };
  const st = (msg, err) => { const s = $('#status'); s.className = err ? 'err' : ''; s.textContent = msg; };
  let info = null, F = null, selTok = 1, probe = null, probeFor = null;

  function init(i) {
    info = i;
    const ls = i.sae.layers;
    const fl = $('#fLayer'); if (ls.length) { fl.min = ls[0]; fl.max = ls[ls.length - 1]; fl.value = ls[Math.floor(ls.length / 2)]; $('#fLayerLbl').textContent = 'after block ' + fl.value; }
    else { $('#fNone').hidden = false; }
    fl.oninput = () => { $('#fLayerLbl').textContent = 'after block ' + fl.value; };
    const sl = $('#sLayer'); sl.max = i.layers - 1; sl.value = Math.round(i.layers / 2); $('#sLayerLbl').textContent = 'block ' + sl.value;
    sl.oninput = () => { $('#sLayerLbl').textContent = 'block ' + sl.value; drawProbe(); };
    $('#cSel').innerHTML = i.concepts.map(c => `<option value="${c.id}">${esc(c.name)} (${esc(c.pos_label)} ↔ ${esc(c.neg_label)})</option>`).join('');
    $('#cSel').onchange = () => { probe = null; runProbe(); };
    $('#sMode').onchange = syncMode; syncMode();
  }
  function syncMode() {
    const f = $('#sMode').value === 'feature';
    $('#sConceptBox').hidden = f; $('#sFeatBox').hidden = !f;
    $('#sStr').value = f ? '0, 60, 120' : '-2, 0, 2';
  }
  function show(tab) { if (tab === 'steer' && !probe) runProbe(); }

  // ---------------------------------------------------------------- features
  async function runFeatures() {
    const prompt = $('#prompt').value.trim(); if (!prompt) return;
    const btn = $('#go'); btn.disabled = true; st('Encoding with the sparse autoencoder… (the first call for a layer downloads it)');
    try {
      F = await api('/api/features', { prompt, layer: +$('#fLayer').value, top: 12 });
      selTok = F.tokens.length - 1; renderFeatures();
      st(`${F.tokens.length} tokens · layer ${F.layer} · ${F.d_sae} features · ${F.seconds}s`);
    } catch (e) { st(e.message, true); }
    btn.disabled = false;
  }
  function bar(v, mx) { return `<span style="display:inline-block;height:8px;width:${Math.round(60 * v / (mx || 1))}px;background:var(--warm);border-radius:2px"></span>`; }
  function renderFeatures() {
    if (!F) return;
    const T = F.tokens.length, link = (f, label) => {
      return F.np ? `<a href="https://www.neuronpedia.org/${F.np}/${f}" target="_blank" rel="noopener" style="color:var(--acc)">${label}</a>`
        : '<span style="color:var(--dim)">no public label for this SAE; test it with Steer</span>';
    };
    const mx = Math.max(...F.top.map(t => t.max), 1e-6);
    const heat = f => F.tokens.map((_, q) => { const a = f.acts[q] || 0, o = q === 0 ? 0.15 : Math.min(1, a / (f.max || 1));
      return `<span title="${esc(F.tokens[q])}: ${a}" style="display:inline-block;width:14px;height:14px;margin-right:1px;border-radius:2px;background:rgba(245,165,36,${o.toFixed(2)});outline:${q === selTok ? '1px solid #fff' : 'none'}"></span>`; }).join('');
    $('#fMain').innerHTML = `
    <section class="panel wide"><h2>Words <small style="color:var(--dim)">(click one)</small></h2>
      <div class="bd-toks">${F.tokens.map((t, q) => `<button data-q="${q}" class="${q === selTok ? 'on' : ''}">${esc(t.replace(/\n/g, '↵') || '·')}</button>`).join('')}</div>
      <p><b>${F.per_token[selTok].length}</b> of the strongest features fire on "${esc(F.tokens[selTok])}" (${F.l0[selTok]} are active in total). Stronger = brighter.</p>
      <table class="t"><tr><th>feature</th><th>activation</th><th></th><th>what it means</th></tr>
      ${F.per_token[selTok].map(([f, a]) => `<tr><td>#${f}</td><td>${a}</td><td>${bar(a, F.per_token[selTok][0][1])}</td><td>${link(f, 'look up on Neuronpedia ↗')} · <button data-steer="${f}">steer with this</button></td></tr>`).join('') || '<tr><td colspan=4>No feature fires here.</td></tr>'}</table></section>
    <section class="panel wide"><h2>Strongest features in the whole prompt</h2>
      <p>Ranked by their peak activation on any word except the first (the start token behaves like an attention sink and has huge, unhelpful activations). Each square is one word; brighter means the feature fires harder there.</p>
      <table class="t"><tr><th>feature</th><th>peak</th><th>by word</th><th></th></tr>
      ${F.top.map(f => `<tr class="row"><td>#${f.id}</td><td>${f.max}</td><td>${heat(f)}</td><td>${link(f.id, 'Neuronpedia ↗')} · <button data-steer="${f.id}">steer</button></td></tr>`).join('')}</table></section>
    <section class="panel"><h2>How faithful is the SAE here?</h2>
      <div class="kv"><div>Features active per word</div><b>${F.mean_l0}</b><div>Share of the state it cannot explain</div><b>${(F.mean_err * 100).toFixed(1)}%</b><div>Average state size</div><b>${F.norm}</b></div>
      <p style="margin-top:6px">The unexplained part is the SAE's reconstruction error: whatever the features miss is still in the model's state, so a feature list is a partial picture. Anything above roughly 20 to 30% deserves caution.</p></section>`;
    $('#fMain').querySelectorAll('[data-q]').forEach(b => b.onclick = () => { selTok = +b.dataset.q; renderFeatures(); });
    $('#fMain').querySelectorAll('[data-steer]').forEach(b => b.onclick = () => steerFeature(F.layer, +b.dataset.steer));
  }
  function steerFeature(layer, f) {
    $('#sMode').value = 'feature'; syncMode(); $('#sLayer').value = layer; $('#sLayerLbl').textContent = 'block ' + layer; $('#sFeat').value = f;
    setTab('steer'); st(`Feature #${f} loaded. Press Generate.`);
  }

  // ---------------------------------------------------------------- steer
  async function runProbe() {
    if (!info || !info.concepts.length) return;
    const id = $('#cSel').value; probeFor = id; $('#probeNote').textContent = 'Measuring how well each layer separates the two poles… (about 40 short prompts)';
    try { probe = await api('/api/concept', { concept: id }); if (probeFor === id) { drawProbe(); $('#sLayer').value = Math.min(info.layers - 1, Math.max(0, probe.best_state - 1)); $('#sLayerLbl').textContent = 'block ' + $('#sLayer').value; drawProbe(); } }
    catch (e) { $('#probeNote').textContent = e.message; }
  }
  function drawProbe() {
    if (!probe) return; const c = $('#cProbe'), W = Math.min(width(c), 640), H = 150, x = setup(c, W, H), L = probe.layers, l0 = 34, t = 8, b = 22;
    const X = l => l0 + (l / L) * (W - l0 - 8), Y = v => t + (1 - (v - 0.4) / 0.6) * (H - t - b);
    x.strokeStyle = '#223'; x.fillStyle = '#9fb0c6'; x.font = '10px ui-monospace,monospace';
    [0.5, 0.75, 1].forEach(v => { x.beginPath(); x.moveTo(l0, Y(v)); x.lineTo(W - 8, Y(v)); x.stroke(); x.textAlign = 'right'; x.fillText(v.toFixed(2), l0 - 4, Y(v) + 3); });
    x.setLineDash([4, 4]); x.strokeStyle = '#f5a52488'; x.beginPath(); x.moveTo(l0, Y(probe.chance_auc)); x.lineTo(W - 8, Y(probe.chance_auc)); x.stroke(); x.setLineDash([]);
    x.strokeStyle = '#5ee1c4'; x.lineWidth = 2; x.beginPath(); probe.auc.forEach((v, l) => l ? x.lineTo(X(l), Y(Math.max(0.4, v))) : x.moveTo(X(l), Y(Math.max(0.4, v)))); x.stroke(); x.lineWidth = 1;
    const sl = +$('#sLayer').value + 1; x.strokeStyle = '#fff'; x.beginPath(); x.moveTo(X(sl), t); x.lineTo(X(sl), H - b); x.stroke();
    x.textAlign = 'center'; x.fillText('layer (state after block)', W / 2, H - 4);
    $('#probeNote').innerHTML = `Held-out accuracy of the <b>${esc(probe.concept.name)}</b> direction at each layer (green; dashed line = best a shuffled-label run reaches by luck). Best ${probe.best_state === 0 ? 'at the <b>embeddings</b> (before any block)' : 'after block <b>' + (probe.best_state - 1) + '</b>'}: AUC ${probe.auc[probe.best_state].toFixed(2)}, ${(probe.acc[probe.best_state] * 100).toFixed(0)}% accurate. At the selected layer the gap between the poles is ${(probe.rel_gap[sl] * 100).toFixed(0)}% of the state size.`;
  }
  async function runSteer() {
    const prompt = $('#prompt').value.trim(); if (!prompt) return;
    const mode = $('#sMode').value, strengths = $('#sStr').value.split(/[ ,]+/).filter(Boolean).map(Number).filter(v => !isNaN(v));
    const body = { prompt, mode, layer: +$('#sLayer').value, strengths, n_tokens: +$('#sN').value, temperature: +$('#sTemp').value };
    if (mode === 'feature') { body.feature = +$('#sFeat').value; body.ablate = $('#sAblate').checked; } else body.concept = $('#cSel').value;
    const btn = $('#go'); btn.disabled = true; st('Generating with and without the intervention…');
    try {
      const d = await api('/api/steer', body); const row = (title, r, extra) => `<tr><td>${title}</td><td>${extra}</td><td style="white-space:pre-wrap">${esc(r.text)}</td></tr>`;
      $('#sOut').innerHTML = `<section class="panel wide"><h2>${esc(d.label)}</h2>
        <p>Strength is ${esc(d.unit)}. The average state size at this layer is ${d.ref_norm.toFixed(0)}. "Changed" counts generated words that differ from the unmodified run; KL is how far the first predicted word's distribution moved.</p>
        <table class="t"><tr><th>run</th><th>effect</th><th>generated text after the prompt</th></tr>
        ${row('unmodified', d.base, `next: ${esc(d.base.top[0].t)} (${(d.base.top[0].p * 100).toFixed(0)}%)`)}
        ${d.runs.map(r => row(`strength ${r.strength}`, r, `size ${(r.rel * 100).toFixed(0)}% of state<br>changed ${r.n_diff}/${d.n_tokens} · KL ${r.kl.toFixed(3)}<br>next: ${esc(r.top[0].t)} (${(r.top[0].p * 100).toFixed(0)}%)`)).join('')}</table></section>`;
      st(`done in ${d.seconds}s`);
    } catch (e) { st(e.message, true); }
    btn.disabled = false;
  }
  return { init, show, runFeatures, runSteer };
})();
