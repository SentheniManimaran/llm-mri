// Compare tab (two prompts side by side) and Patch tab (activation patching).
// Relies on helpers defined in index.html: $, setup, width, cmap, rowScale, vis, trunc, showTip, hideTip, S.
const CMPX = (() => {
  const st = { cp: null, pt: null };
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const pct = v => (v * 100).toFixed(v < 0.01 && v > 0 ? 2 : 1) + '%';
  const WARM = '#f5a524', BLUE = '#6db1ff';

  async function post(url, body) {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || r.statusText);
    return j;
  }
  async function run(label, fn) {
    const btn = $('#go'), s = $('#status');
    btn.disabled = true; s.className = ''; s.textContent = label + '…';
    try { await fn(); } catch (e) { s.className = 'err'; s.textContent = label + ' failed: ' + e.message; }
    btn.disabled = false;
  }
  const tokRow = (toks, differs) => `<div class="tokrow">${toks.map((t, i) => `<span class="${differs && differs[i] ? 'd' : ''}">${esc(vis(t))}</span>`).join('')}</div>`;

  // ---------- layer x token heat map ----------
  function heat(c, o) {
    const T = o.tokens.length, W = width(c), left = 40, top = 6, ch = o.ch || 20, bottom = 64, cw = (W - left - 4) / T;
    const x = setup(c, W, top + o.rows * ch + bottom);
    for (let l = 0; l < o.rows; l++) {
      const y = top + (o.rows - 1 - l) * ch;
      x.fillStyle = '#7a8aa0'; x.font = '10px ui-monospace,monospace'; x.textAlign = 'right'; x.textBaseline = 'middle';
      x.fillText(o.rowLabel ? o.rowLabel(l) : l, left - 6, y + ch / 2);
      for (let p = 0; p < T; p++) {
        const v = o.cell(l, p);
        x.fillStyle = v.color; x.fillRect(left + p * cw, y, Math.ceil(cw), ch - 1);
        if (v.text && cw >= 34) {
          x.fillStyle = v.dark ? '#000' : '#fff'; x.font = '10px ui-monospace,monospace'; x.textAlign = 'center';
          x.fillText(v.text, left + p * cw + cw / 2, y + ch / 2);
        }
      }
    }
    for (let p = 0; p < T; p++) {
      x.save(); x.translate(left + p * cw + cw / 2, top + o.rows * ch + 6); x.rotate(Math.PI / 3);
      x.fillStyle = o.mark && o.mark[p] ? WARM : '#9fb0c6'; x.font = '10px ui-monospace,monospace'; x.textAlign = 'left'; x.textBaseline = 'middle';
      x.fillText(trunc(o.tokens[p], 9), 0, 0); x.restore();
    }
    c.onmousemove = e => {
      const b = c.getBoundingClientRect(), p = Math.floor((e.clientX - b.left - left) / cw), l = o.rows - 1 - Math.floor((e.clientY - b.top - top) / ch);
      p < 0 || p >= T || l < 0 || l >= o.rows ? hideTip() : showTip(e, o.tip(l, p));
    };
    c.onmouseleave = hideTip;
  }

  // ---------- simple line chart over layers ----------
  function lines(c, o) {
    const W = width(c), H = o.h || 200, x = setup(c, W, H), left = 46, right = 14, top = 14, bot = 26, pw = W - left - right, ph = H - top - bot;
    const all = o.series.flatMap(s => s.values);
    let lo = Math.min(...all, o.zero ? 0 : Infinity), hi = Math.max(...all, o.zero ? 0 : -Infinity);
    if (!(hi > lo)) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
    const n = o.series[0].values.length, X = i => left + (i / (n - 1)) * pw, Y = v => top + (1 - (v - lo) / (hi - lo)) * ph;
    x.font = '10px ui-monospace,monospace'; x.fillStyle = '#7a8aa0'; x.textBaseline = 'middle'; x.textAlign = 'right';
    x.fillText(hi.toFixed(2), left - 6, top); x.fillText(lo.toFixed(2), left - 6, top + ph);
    if (lo < 0 && hi > 0) { x.strokeStyle = '#3a4658'; x.beginPath(); x.moveTo(left, Y(0)); x.lineTo(left + pw, Y(0)); x.stroke(); x.fillText('0', left - 6, Y(0)); }
    x.textAlign = 'center'; x.textBaseline = 'top';
    const step = n > 14 ? 2 : 1;
    for (let i = 0; i < n; i += step) x.fillText(i, X(i), top + ph + 6);
    x.fillText(o.xlabel || 'layer', left + pw / 2, top + ph + 16);
    o.series.forEach(s => {
      x.strokeStyle = s.color; x.lineWidth = 2; x.setLineDash(s.dash || []); x.beginPath();
      s.values.forEach((v, i) => i ? x.lineTo(X(i), Y(v)) : x.moveTo(X(i), Y(v))); x.stroke(); x.setLineDash([]);
      x.fillStyle = s.color; s.values.forEach((v, i) => { x.beginPath(); x.arc(X(i), Y(v), 2.5, 0, 7); x.fill(); });
    });
    x.textAlign = 'left'; x.textBaseline = 'middle'; let lx = left + 8;
    o.series.forEach(s => { x.fillStyle = s.color; x.fillRect(lx, top + 2, 10, 3); x.fillStyle = '#9fb0c6'; x.fillText(s.name, lx + 14, top + 4); lx += 22 + s.name.length * 6.2; });
    c.onmousemove = e => {
      const b = c.getBoundingClientRect(), i = Math.round((e.clientX - b.left - left) / pw * (n - 1));
      i < 0 || i >= n ? hideTip() : showTip(e, `layer ${i}\n` + o.series.map(s => `${s.name}: ${s.values[i]}`).join('\n'));
    };
    c.onmouseleave = hideTip;
  }

  // =====================================================  COMPARE
  function drawCompare() {
    const d = st.cp; if (!d) return;
    const L = d.n_layers, main = $('#cpMain'), same = d.same_length;
    const sameAns = d.answer_a === d.answer_b;
    main.innerHTML = `
      <section class="panel wide"><h2>The two prompts <span class="badge ${same ? 'good' : 'warn'}">${same ? 'same length: token-by-token comparison' : 'different lengths: last word only'}</span></h2>
        <p>${same ? 'Orange tokens differ between the prompts. Everything on this tab shows what that difference does inside the model.' : 'The prompts have different numbers of tokens, so words can\'t be paired up. The comparisons below use the last word of each prompt, which is where the model makes its prediction. For a word-by-word view, use two prompts with the same token count.'}</p>
        <div class="two"><div><h3>Prompt A · ${d.tokens_a.length} tokens</h3>${tokRow(d.tokens_a, same ? d.differs : null)}</div>
        <div><h3>Prompt B · ${d.tokens_b.length} tokens</h3>${tokRow(d.tokens_b, same ? d.differs : null)}</div></div>
        <div class="kv"><span>model's answer to A</span><b>${esc(vis(d.answer_a))}</b><span>model's answer to B</span><b>${esc(vis(d.answer_b))}</b></div></section>
      <section class="panel wide"><h2>How far apart are they inside the model?</h2>
        <p>${same ? 'Each cell is the distance between the two prompts\' internal states for that word and layer (0 = identical, brighter = further apart). The model reads left to right, so words before the first difference are identical.'
               : 'The prompts have different lengths, so words cannot be matched up. This line is the distance between their last words\' internal states at each layer.'}</p>
        <canvas id="cpDist"></canvas></section>
      <section class="panel"><h2>${sameAns ? 'Confidence in the shared answer' : 'Where do the two verdicts split?'}</h2>
        <p id="cpSplitP"></p><canvas id="cpSplit"></canvas><div class="note" id="cpSplitNote"></div></section>
      <section class="panel"><h2>The guess at each layer <span class="badge">after the last word</span></h2>
        <p>What the model would predict if it stopped at that layer (logit lens). Orange = the two prompts disagree at that layer.</p>
        <div class="scroll" id="cpLens"></div></section>
      <section class="panel wide"><h2>Where the last word looks <span class="badge">average of heads</span></h2>
        <p>Attention of the final word of each prompt, per layer (rows are blocks 1 to ${L}).</p>
        <div class="two"><div><h3>Prompt A</h3><canvas id="cpAttA"></canvas></div><div><h3>Prompt B</h3><canvas id="cpAttB"></canvas></div></div></section>
      <section class="panel wide"><h2>Activation size</h2><p>Same view as the Scan tab, for both prompts. Colour is scaled per layer.</p>
        <div class="two"><div><h3>Prompt A</h3><canvas id="cpNormA"></canvas></div><div><h3>Prompt B</h3><canvas id="cpNormB"></canvas></div></div></section>`;

    // distance
    if (same) {
      const mx = Math.max(...d.rel.flat(), 1e-9);
      heat($('#cpDist'), {
        rows: L + 1, tokens: d.tokens_a, mark: d.differs,
        cell: (l, p) => { const v = d.rel[l][p]; return { color: cmap(Math.sqrt(v / mx)), text: v ? v.toFixed(2) : '', dark: v / mx > 0.3 }; },
        tip: (l, p) => `layer ${l}\nA "${vis(d.tokens_a[p])}"  vs  B "${vis(d.tokens_b[p])}"\ndistance ${d.rel[l][p]}\ncosine similarity ${d.cos[l][p]}`,
      });
    } else {
      lines($('#cpDist'), { h: 190, series: [{ name: 'distance, last word', values: d.rel_last, color: WARM }, { name: 'cosine similarity', values: d.cos_last, color: BLUE }], zero: true });
    }

    // verdict split
    const p = $('#cpSplitP'), note = $('#cpSplitNote');
    if (sameAns) {
      p.textContent = `Both prompts end with "${vis(d.answer_a)}". The lines show the probability the model would give that answer at each layer.`;
      lines($('#cpSplit'), { h: 200, series: [{ name: 'in prompt A', values: d.prob_a_in_a, color: WARM }, { name: 'in prompt B', values: d.prob_a_in_b, color: BLUE }], min: 0 });
      note.textContent = 'The answer is the same, so there is no split to find. Compare when each line rises.';
    } else {
      p.textContent = `Score = how much the model prefers A's answer ("${vis(d.answer_a)}") over B's ("${vis(d.answer_b)}") at each layer. Above zero favours A's answer.`;
      lines($('#cpSplit'), { h: 200, zero: true, series: [{ name: 'while reading A', values: d.ld_a, color: WARM }, { name: 'while reading B', values: d.ld_b, color: BLUE }] });
      const k = d.ld_a.findIndex((v, i) => v > 0 && d.ld_b[i] < 0);
      note.textContent = k >= 0 ? `First layer where A leans to its own answer and B to its own: layer ${k}. Before that, the model's internal verdicts hadn't separated.`
                               : 'The two lines never fully separate in sign. The prompts do not clearly pull the model in opposite directions.';
    }

    // lens table
    let rows = '<table class="t"><tr><th>layer</th><th>prompt A</th><th>prompt B</th></tr>';
    for (let l = L; l >= 0; l--) {
      const a = d.lens_a[l][0], b = d.lens_b[l][0], diff = a[0] !== b[0];
      rows += `<tr><td>${l}</td><td>${esc(vis(a[0]))} <span style="color:var(--dim)">${pct(a[1])}</span></td><td style="${diff ? 'color:var(--warm)' : ''}">${esc(vis(b[0]))} <span style="color:var(--dim)">${pct(b[1])}</span></td></tr>`;
    }
    $('#cpLens').innerHTML = rows + '</table>';

    // attention + norms
    const att = (id, toks, A) => heat($(id), { rows: L, tokens: toks, rowLabel: l => l + 1, ch: 18,
      cell: (l, q) => ({ color: cmap(Math.sqrt(A[l][q])) }), tip: (l, q) => `block ${l + 1}: last word looks at "${vis(toks[q])}"\nweight ${(A[l][q] * 100).toFixed(1)}%` });
    att('#cpAttA', d.tokens_a, d.att_last_a); att('#cpAttB', d.tokens_b, d.att_last_b);
    const nm = (id, toks, N) => { const sc = N.map(rowScale); heat($(id), { rows: L + 1, tokens: toks, ch: 16,
      cell: (l, q) => ({ color: cmap(Math.sqrt(Math.min(1, N[l][q] / sc[l]))) }), tip: (l, q) => `layer ${l}, "${vis(toks[q])}"\nactivation size ${N[l][q]}` }); };
    nm('#cpNormA', d.tokens_a, d.norms_a); nm('#cpNormB', d.tokens_b, d.norms_b);
  }

  function runCompare() {
    const a = $('#prompt').value.trim(), b = $('#cpB').value.trim();
    if (!a || !b) { $('#status').className = 'err'; $('#status').textContent = 'Enter both Prompt A (top box) and Prompt B.'; return; }
    return run('Comparing', async () => {
      const t0 = performance.now();
      st.cp = await post('/api/compare', { a, b }); drawCompare();
      $('#status').textContent = `Compared two prompts in ${((performance.now() - t0) / 1000).toFixed(1)}s`;
    });
  }

  // =====================================================  PATCH
  function patchScore() { return $('#ptMode').value; }
  function drawPatch() {
    const d = st.pt; if (!d) return;
    const L = d.n_layers, T = d.tokens_clean.length, main = $('#ptMain');
    const g = d[patchScore()], isR = patchScore() === 'restore';
    const nd = d.differs.filter(Boolean).length;
    main.innerHTML = `
      <section class="panel wide"><h2>The setup <span class="badge good">${nd} differing token${nd === 1 ? '' : 's'}</span></h2>
        <p>The model gives different answers to these two prompts. Patching asks: <b>which internal state carries that difference?</b> Orange tokens are the ones that differ.</p>
        <div class="two"><div><h3>Clean prompt → "${esc(vis(d.correct))}"${d.auto.correct ? '' : ' (your choice)'}</h3>${tokRow(d.tokens_clean, d.differs)}
          <div class="kv"><span>model's top guess</span><b>${esc(vis(d.clean.top))}</b><span>P(${esc(vis(d.correct))})</span><b>${pct(d.clean.p_correct)}</b><span>P(${esc(vis(d.wrong))})</span><b>${pct(d.clean.p_wrong)}</b><span>score gap</span><b>${d.clean.gap}</b></div></div>
        <div><h3>Corrupted prompt → "${esc(vis(d.wrong))}"${d.auto.wrong ? '' : ' (your choice)'}</h3>${tokRow(d.tokens_corrupted, d.differs)}
          <div class="kv"><span>model's top guess</span><b>${esc(vis(d.corrupted.top))}</b><span>P(${esc(vis(d.correct))})</span><b>${pct(d.corrupted.p_correct)}</b><span>P(${esc(vis(d.wrong))})</span><b>${pct(d.corrupted.p_wrong)}</b><span>score gap</span><b>${d.corrupted.gap}</b></div></div></div></section>
      <section class="panel wide"><h2>Patching map <span class="badge">${isR ? 'restore: is this spot sufficient?' : 'break: is this spot necessary?'}</span></h2>
        <p>${isR ? `Each cell: run the <b>corrupted</b> prompt, but paste in the <b>clean</b> internal state of that word at that layer. The score is how much of the clean answer comes back (100% = fully restored).`
                  : `Each cell: run the <b>clean</b> prompt, but paste in the <b>corrupted</b> internal state of that word at that layer. The score is how much of the clean answer is lost (100% = fully destroyed).`}
          Layer n means the state entering block n (layer 0 = the word embedding).</p>
        <canvas id="ptMap"></canvas><div class="note" id="ptRead"></div></section>
      <section class="panel"><h2>Strongest spots</h2><p>The ten cells with the highest score in the current view.</p><div class="scroll" id="ptTop"></div></section>
      <section class="panel"><h2>How to read this</h2><div class="note" style="font-size:12.5px;line-height:1.55">
        <p><b>Bright cell</b> = copying the state at that word and layer moves the answer. A dark cell means that spot does not matter on its own.</p>
        <p><b>Restore vs break.</b> A spot can be enough to bring the answer back without being the only route (so it restores but doesn't break), or it can be needed without being enough. Check both before you say a spot "carries" the answer.</p>
        <p><b>The usual picture.</b> The differing word matters in early layers. Later, its information is copied to the last word, so the bright region moves right and up.</p>
        <p><b>Caution.</b> One prompt pair is an anecdote. Try several pairs, and remember these scores describe the residual stream only, not individual attention heads or neurons. Scores slightly below 0 or above 100% are possible and normal.</p></div></section>`;

    const diffTokMark = d.differs;
    heat($('#ptMap'), {
      rows: L, tokens: d.tokens_clean, mark: diffTokMark, ch: 24,
      cell: (l, p) => {
        const v = g[l][p];
        if (p < d.first_diff) return { color: '#0a0e14', text: '' };
        if (v < -0.02) return { color: `rgb(${20 + 20 * Math.min(1, -v)},${40 + 70 * Math.min(1, -v)},${90 + 140 * Math.min(1, -v)})`, text: Math.round(v * 100), dark: false };
        const t = Math.min(1, Math.max(0, v));
        return { color: cmap(t), text: Math.round(v * 100) || '', dark: t > 0.55 };
      },
      tip: (l, p) => {
        const v = g[l][p], cl = vis(d.tokens_clean[p]), co = vis(d.tokens_corrupted[p]);
        if (p < d.first_diff) return `"${cl}" is identical in both prompts and comes before the first difference, so patching it changes nothing.`;
        return isR ? `layer ${l}, word "${cl}" (clean) / "${co}" (corrupted)\npasting the clean state into the corrupted run restores ${Math.round(v * 100)}% of the answer`
                   : `layer ${l}, word "${cl}" (clean) / "${co}" (corrupted)\npasting the corrupted state into the clean run destroys ${Math.round(v * 100)}% of the answer`;
      },
    });

    // plain-language readout, from the numbers
    const col = p => g.map(r => r[p]), last = T - 1, bits = [];
    const lastOn = col(last).findIndex(v => v >= 0.5);
    if (nd === 1) {
      const fd = d.first_diff, fl = col(fd).map((v, l) => (v >= 0.5 ? l : -1)).filter(l => l >= 0);
      if (fl.length && fd !== last) bits.push(`The differing word's own state is enough to restore the answer up to layer ${Math.max(...fl)}, then stops mattering on its own.`);
    }
    if (lastOn >= 0 && last !== d.first_diff) bits.push(`The last word's state restores at least half the answer from layer ${lastOn} on.`);
    $('#ptRead').textContent = bits.length ? 'In this run: ' + bits.join(' ') : 'No single cell restores or breaks half the answer by itself in this view. The information may be spread across several words or layers.';

    const cells = []; g.forEach((r, l) => r.forEach((v, p) => { if (p >= d.first_diff) cells.push({ l, p, v }); }));
    cells.sort((a, b) => b.v - a.v);
    $('#ptTop').innerHTML = '<table class="t"><tr><th>layer</th><th>word</th><th>score</th></tr>' + cells.slice(0, 10).map(c =>
      `<tr><td>${c.l}</td><td>${esc(vis(d.tokens_clean[c.p]))}${d.differs[c.p] ? ` <span style="color:var(--dim)">(↔ ${esc(vis(d.tokens_corrupted[c.p]))})</span>` : ''}</td><td>${Math.round(c.v * 100)}%</td></tr>`).join('') + '</table>';
  }

  function runPatch() {
    const clean = $('#prompt').value.trim(), corrupted = $('#ptB').value.trim();
    if (!clean || !corrupted) { $('#status').className = 'err'; $('#status').textContent = 'Enter the clean prompt (top box) and the corrupted prompt.'; return; }
    return run('Patching', async () => {
      const t0 = performance.now();
      st.pt = await post('/api/patch', { clean, corrupted, correct: $('#ptC').value, wrong: $('#ptW').value });
      drawPatch();
      $('#status').textContent = `Patched ${st.pt.n_layers} layers × ${st.pt.tokens_clean.length} words, both directions, in ${((performance.now() - t0) / 1000).toFixed(1)}s`;
    });
  }

  $('#ptMode').onchange = drawPatch;
  addEventListener('resize', () => { clearTimeout(window._rz2); window._rz2 = setTimeout(() => { if (S.tab === 'compare') drawCompare(); if (S.tab === 'patch') drawPatch(); }, 120); });

  return {
    runCompare, runPatch,
    show(tab) { if (tab === 'compare') drawCompare(); else drawPatch(); },
    setPair(tab, b) { if (tab === 'compare') $('#cpB').value = b; else { $('#ptB').value = b; $('#ptC').value = ''; $('#ptW').value = ''; } },
  };
})();
