/* ==========================================================================
   app.js — fills the page from window.DATA, wires the tabs and controls.
   Chart drawing lives in js/charts.js.
   ========================================================================== */
(function () {
  'use strict';
  const D = window.DATA;
  const $ = (id) => document.getElementById(id);
  const f2 = (v) => v.toFixed(2), f3 = (v) => v.toFixed(3), f4 = (v) => v.toFixed(4);
  const pct1 = (v) => (v * 100).toFixed(1) + '%';
  const int = (v) => v.toLocaleString('en-US');
  const stars = (n) => '★'.repeat(n) + '☆'.repeat(5 - n);
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  const m = D.meta;
  const R = Object.fromEntries(D.ranking_results.map((r) => [r.name, r]));
  const RT = Object.fromEntries(D.rating_results.map((r) => [r.name, r]));
  const PB = Object.fromEntries(D.popularity_bias.map((r) => [r.model, r]));
  const pop = R['Most-Popular'], pure = R['PureSVD'], mfR = R['Biased MF (RMSE-tuned)'], mfN = R['Biased MF (nDCG-tuned)'];
  const mfRating = RT['Biased MF / SGD'];

  /* ---------------------------------------------------------- header + KPIs */
  $('pills').innerHTML = [
    ['1.00M', 'ratings'], [int(m.n_users), 'users'], [int(m.n_movies), 'movies'],
    [m.sparsity_pct + '%', 'sparse'], ['80/10/10', 'time-aware split']
  ].map((p) => `<span class="pill"><b>${p[0]}</b> ${p[1]}</span>`).join('');

  const ndcgLift = (pure.ndcg / pop.ndcg - 1) * 100;
  const recallX = pure.recall / pop.recall;
  $('kpis').innerHTML = [
    ['k1', 'Best RMSE', f4(mfRating.rmse), `MAE ${f4(mfRating.mae)} · Biased MF ${mfRating.sub}`],
    ['k2', 'Best nDCG@10 (PureSVD)', f4(pure.ndcg), `vs ${f4(pop.ndcg)} Most-Popular · +${ndcgLift.toFixed(0)}%`],
    ['k3', 'Biased MF as a ranker', f4(mfR.ndcg), `nDCG@10 · below Most-Popular (${f4(pop.ndcg)})`],
    ['k4', 'Matrix sparsity', m.sparsity_pct + '%', `only ${m.density_pct}% of cells filled`],
    ['k5', 'Test ratings', int(m.test), `train ${int(m.train)} · val ${int(m.val)}`]
  ].map((x) => `<div class="kpi ${x[0]}"><div class="lab">${x[1]}</div><div class="val">${x[2]}</div><div class="note">${x[3]}</div></div>`).join('');

  /* rail ring */
  $('ringArc').style.strokeDashoffset = 295.3 * (1 - Math.min(ndcgLift / 100, 1));
  $('ringVal').textContent = '+' + ndcgLift.toFixed(0) + '%';
  $('railStat').innerHTML = `PureSVD finds <b>${recallX.toFixed(1)}×</b> more held-out favourites<br>than Most-Popular (Recall@10)`;

  /* -------------------------------------------------------------- small helpers */
  function table(head, rows) {
    return `<table class="data"><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>`;
  }

  /* ---------------------------------------------------------------- RATINGS */
  function buildRatings() {
    const rd = D.rating_dist;
    const mode = rd.labels[rd.counts.indexOf(Math.max(...rd.counts))];
    $('capRating').textContent = `Ratings skew high — ${mode}★ is the mode; mean ${m.global_mean}/5.`;
    const ua = D.user_activity;
    $('capActivity').textContent = `A few power-users dominate: median ${ua.median} ratings/user, max ${int(ua.max)}, min ${ua.min}.`;
    const tot = m.train + m.val + m.test;
    const seg = (label, n, color, sub) => `<div style="flex:${n};background:${color};padding:11px 13px;min-width:0">
      <div style="font-weight:600">${label}</div><div style="font-size:12px;opacity:.85">${int(n)} ratings · ${(n / tot * 100).toFixed(1)}%</div>
      <div style="font-size:11.5px;opacity:.7;margin-top:2px">${sub}</div></div>`;
    $('splitBar').innerHTML = `<div style="display:flex;border-radius:10px;overflow:hidden;border:1px solid var(--border)">
      ${seg('Train (oldest)', m.train, 'rgba(134,164,204,.26)', 'fits the model')}
      ${seg('Validation', m.val, 'rgba(209,184,135,.26)', 'k, λ, epochs')}
      ${seg('Test (newest)', m.test, 'rgba(122,184,171,.28)', 'touched once')}</div>
      <p class="note-line">Temporal order train ≤ validation ≤ test was asserted for all ${int(m.n_users)} users.
      Items absent from train: <b>${m.cold_items_val_pct}%</b> of validation and <b>${m.cold_items_test_pct}%</b> of test ratings; cold-start users: <b>0</b> (every user keeps ≥ 16 training ratings).
      Final models are retrained on train + validation and evaluated once on test.</p>`;
    Charts.ratings();
  }

  /* ---------------------------------------------------------------- CATALOG */
  function buildCatalog() {
    const lt = D.longtail;
    $('capTail').textContent = `Movies ranked by popularity (log scale). The top 20% of films capture ${lt.top20_share_pct}% of all ratings; ${lt.half_pct_movies}% of films make half of them.`;
    Charts.catalog();
  }

  /* ----------------------------------------------------------------- MODELS */
  function buildModels() {
    const minR = Math.min(...D.rating_results.map((r) => r.rmse));
    const minM = Math.min(...D.rating_results.map((r) => r.mae));
    $('tblRating').innerHTML = table(['Model', 'RMSE', 'MAE'], D.rating_results.map((r) =>
      `<tr><td>${r.name}${r.sub ? `<small>${r.sub}</small>` : ''}</td>
       <td class="${r.rmse === minR ? 'best' : ''}">${f4(r.rmse)}</td><td class="${r.mae === minM ? 'best' : ''}">${f4(r.mae)}</td></tr>`));
    const g = RT['Global mean'].rmse, b = RT['Bias model'].rmse, k = RT['Item-kNN'].rmse, f = mfRating.rmse;
    $('noteRating').innerHTML = `Biased MF trained by SGD is the most accurate rating model: <b>${((1 - f / k) * 100).toFixed(1)}%</b> better than Item-kNN, <b>${((1 - f / b) * 100).toFixed(1)}%</b> than the bias model and <b>${((1 - f / g) * 100).toFixed(0)}%</b> than the global mean.`;

    const mx = (key) => Math.max(...D.ranking_results.map((r) => r[key]));
    $('tblRank').innerHTML = table(['Model', 'Recall@10', 'nDCG@10', 'Coverage', 'Pop. pct'], D.ranking_results.map((r) =>
      `<tr><td>${r.name}${r.sub ? `<small>${r.sub}</small>` : ''}</td>
       <td class="${r.recall === mx('recall') ? 'best' : r.recall < pop.recall ? 'warn' : ''}">${f4(r.recall)}</td>
       <td class="${r.ndcg === mx('ndcg') ? 'best' : r.ndcg < pop.ndcg ? 'warn' : ''}">${f4(r.ndcg)}</td>
       <td>${pct1(r.coverage)}</td><td>${f3(r.avg_pop)}</td></tr>`));
    const fo = D.mf_factors_only.rmse_opt;
    $('noteRank').innerHTML = `<b>The picture reverses.</b> RMSE-tuned Biased MF reaches Recall@10 ${f3(mfR.recall)}, below Most-Popular (${f3(pop.recall)}); even the nDCG-tuned MF (${f3(mfN.recall)}) stays under it. Without its item bias, the RMSE-tuned factors alone score ${f3(fo.recall)}. Red = below Most-Popular.`;
    Charts.models();
  }

  /* ----------------------------------------------------------------- TUNING */
  function heat(id, key, better, fmt) {
    const G = D.mf_grid, cells = G.cells;
    const vals = cells.map((c) => c[key]), lo = Math.min(...vals), hi = Math.max(...vals);
    const bestV = better === 'low' ? lo : hi;
    let h = `<div class="heat" style="grid-template-columns:54px repeat(${G.lam.length},1fr)"><div class="hh">k \\ λ</div>` +
      G.lam.map((l) => `<div class="hh">λ = ${l}</div>`).join('');
    G.k.forEach((k) => {
      h += `<div class="hh">k = ${k}</div>`;
      G.lam.forEach((l) => {
        const c = cells.find((x) => x.k === k && x.lam === l);
        const t = hi === lo ? 0 : better === 'low' ? (hi - c[key]) / (hi - lo) : (c[key] - lo) / (hi - lo);
        h += `<div class="hc ${c[key] === bestV ? 'star' : ''}" style="background:rgba(122,184,171,${(0.07 + 0.5 * t).toFixed(3)})" title="best epoch ${c.epoch}">${fmt(c[key])}<small>epoch ${c.epoch}</small></div>`;
      });
    });
    $(id).innerHTML = h + `</div><div class="legend-line"><span class="sw"></span>best cell of the grid</div>`;
  }
  function buildTuning() {
    heat('heatRmse', 'rmse', 'low', f4);
    heat('heatNdcg', 'ndcg', 'high', f4);

    const lr = D.lr_schedules, bestB = Math.min(...lr.map((r) => r.best));
    $('tblLr').innerHTML = table(['Schedule', 'Best val RMSE', 'At epoch', 'Final'], lr.map((r) =>
      `<tr><td>${r.name}</td><td class="${r.best === bestB ? 'best' : ''}">${f4(r.best)}</td><td>${r.epoch}</td>
       <td class="${r.final - r.best > 0.001 ? 'warn' : ''}">${f4(r.final)}</td></tr>`));

    const cells = D.mf_grid.cells, at05 = cells.filter((c) => c.lam === 0.05).map((c) => c.rmse);
    const bR = cells.reduce((a, c) => (c.rmse < a.rmse ? c : a)), bN = cells.reduce((a, c) => (c.ndcg > a.ndcg ? c : a));
    const sp = D.sparsity_study;
    $('tuningNote').innerHTML =
      `<b>λ matters far more than k.</b> At λ = 0.05 the validation RMSE is almost flat in k (<span class="hl">${f4(Math.min(...at05))}–${f4(Math.max(...at05))}</span> for k = 10…100). With λ = 0.01 large k over-fits within 7–12 epochs; with λ = 0.1 the model under-fits.<br><br>
       <b>Two objectives, two winners.</b> Validation RMSE is best at k = ${bR.k}, λ = ${bR.lam} (<span class="hl">${f4(bR.rmse)}</span>, ${bR.epoch} epochs). Validation nDCG@10 is best at k = ${bN.k}, λ = ${bN.lam} (<span class="hl">${f4(bN.ndcg)}</span>, only ${bN.epoch} epochs) — weak regularisation and short training.<br><br>
       <b>More history helps.</b> Test RMSE falls from <span class="hl">${f4(sp.rmse[0])}</span> with 10% of the history to <span class="hl">${f4(sp.rmse[sp.rmse.length - 1])}</span> with all of it.`;
    Charts.tuning();
  }

  /* --------------------------------------------------------- RECOMMENDATIONS */
  function recBadge(r) {
    if (r.hit) return '<span class="rbadge hit">✓ hit</span>';
    if (r.n < 50) return `<span class="rbadge warn" title="very few ratings">⚠ ${r.n} ratings</span>`;
    return `<span class="rbadge dim">${int(r.n)} ratings</span>`;
  }
  function renderUser() {
    const uid = $('userSel').value, model = $('modelSel').value;
    const u = D.user_recs[uid], recs = u.recs[model];
    const hits = recs.filter((r) => r.hit).length;
    $('userMeta').textContent = `${u.n_ratings} ratings · ${hits}/10 hits`;
    $('likedBox').innerHTML = u.liked.map((l) => `<span class="chip"><b>${stars(l.rating)}</b> ${esc(l.title)}</span>`).join('');
    $('recList').innerHTML = recs.map((r, i) => `<li><span class="rank">${i + 1}</span>
      <span class="rtitle">${esc(r.title)}<small>${esc(r.genres)}</small></span>${recBadge(r)}</li>`).join('');
    const held = u.held.slice(0, 5).map(esc).join(' · ');
    $('heldNote').innerHTML = `<b>Held-out test favourites</b> (rating ≥ 4, never seen by any model): ${u.n_held}${held ? ' — e.g. ' + held : ''}.
      A <b>✓ hit</b> means the film is one of them; ⚠ marks films with fewer than 50 ratings.`;
  }
  function renderSimilar() {
    const t = $('movieSel').value, s = D.similar[t];
    $('simCap').innerHTML = `Genres: <b style="color:var(--text)">${esc(s.genres)}</b> — nearest neighbours by cosine similarity of the item factors (selected k = 10 model, movies with ≥ 50 ratings).`;
    $('simList').innerHTML = s.neighbors.map((n, i) => `<li><span class="rank">${i + 1}</span>
      <span class="rtitle">${esc(n.title)}<small>${esc(n.genres)}</small></span><span class="rbadge">${f2(n.sim)} sim</span></li>`).join('');
  }
  function buildRecs() {
    $('userSel').innerHTML = D.sample_users.map((u) => `<option value="${u}">User #${u + 1}</option>`).join('');
    $('modelSel').innerHTML = D.model_names.map((n) => `<option ${n === 'PureSVD' ? 'selected' : ''}>${n}</option>`).join('');
    $('movieSel').innerHTML = D.feature_titles.map((t) => `<option>${esc(t)}</option>`).join('');
    $('userSel').onchange = $('modelSel').onchange = renderUser;
    $('movieSel').onchange = renderSimilar;
    renderUser(); renderSimilar();
  }

  /* -------------------------------------------------------------- EMBEDDINGS */
  function embNote(model) {
    const p = D.embedding.purity, v = p[model];
    $('embNote').innerHTML = `<b>How much structure is there?</b> The 10 nearest neighbours of a film in factor space (${model === 'k10' ? 'k = 10' : 'k = 50'} model) share its dominant genre
      <b>${(v * 100).toFixed(1)}%</b> of the time — <b>×${(v / p.chance).toFixed(1)}</b> the ${(p.chance * 100).toFixed(1)}% expected by chance, but still well under half.
      Both numbers come from notebook 04 (k = 10: ${(p.k10 * 100).toFixed(1)}%, k = 50: ${(p.k50 * 100).toFixed(1)}%). t-SNE shows compact regions for some genres and a mixed centre; PCA keeps only two directions of variance and shows little genre structure.`;
  }
  function buildEmbed() {
    $('embCap').textContent = `${int(D.embedding.n)} movies with ≥ 50 ratings: item factors q_i of the biased-MF model, projected to 2-D and coloured by dominant genre. The model was never told the genres — any structure comes from rating co-occurrence alone. Hover for titles; click a genre to toggle it.`;
    const e = Charts.embedding();
    const gf = $('gfilter');
    gf.innerHTML = e.groups.map((g, i) => `<button class="gchip" data-i="${i}"><span class="dot" style="background:${e.colors[g]}"></span>${g}</button>`).join('');
    gf.querySelectorAll('.gchip').forEach((ch) => ch.addEventListener('click', () => {
      const meta = e.chart.getDatasetMeta(+ch.dataset.i);
      meta.hidden = !meta.hidden;
      ch.classList.toggle('off', meta.hidden);
      e.chart.update();
    }));
    const wire = (id, which) => $(id).addEventListener('click', (ev) => {
      const b = ev.target.closest('button'); if (!b) return;
      $(id).querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
      Charts.embedUpdate(which === 'model' ? b.dataset.v : null, which === 'proj' ? b.dataset.v : null);
      if (which === 'model') embNote(b.dataset.v);
    });
    wire('segModel', 'model'); wire('segProj', 'proj');
    embNote('k10');
  }

  /* ------------------------------------------------------------- DIAGNOSTICS */
  function buildDiag() {
    $('tblBias').innerHTML = table(['Model', 'Coverage', 'Gini of exposure', 'Mean popularity pct.', '% recs from tail', '% recs < 50 ratings'],
      D.popularity_bias.map((r) => `<tr><td>${r.model}</td><td>${pct1(r.coverage)}</td><td>${f3(r.gini)}</td><td>${f3(r.mean_pop)}</td>
        <td>${r.tail.toFixed(1)}</td><td class="${r.lt50 > 10 ? 'warn' : ''}">${r.lt50.toFixed(1)}</td></tr>`));
    const mf = PB['Biased MF (RMSE-tuned)'], pu = PB['PureSVD'], po = PB['Most-Popular'], kn = PB['Item-kNN'];
    const persMin = Math.min(...D.popularity_bias.filter((r) => r.model !== 'Most-Popular').map((r) => r.coverage)) * 100;
    const persMax = Math.max(...D.popularity_bias.map((r) => r.coverage)) * 100;
    const cs = D.coldstart, iu = cs.item, uu = cs.user;
    $('biasNote').innerHTML =
      `<b>Main finding — two jobs, two models.</b> Biased MF is the best <span class="hl">rating predictor</span> (RMSE ${f4(mfRating.rmse)}) but, tuned for RMSE, a poor <span class="hl">Top-N ranker</span>: Recall@10 ${f3(mfR.recall)} vs ${f3(pop.recall)} for Most-Popular. The explicit-feedback loss only sees ratings users chose to give, so it over-trusts obscure films with a few enthusiastic ratings — <span class="hl">${mf.lt50.toFixed(0)}%</span> of its Top-10 items have fewer than 50 ratings (PureSVD: ${pu.lt50.toFixed(0)}%). Low RMSE does not mean a good top-N list.<br><br>
       <b>Popularity bias.</b> Most-Popular exposes only <span class="hl">${(po.coverage * 100).toFixed(1)}%</span> of the catalogue; personalised models reach ${persMin.toFixed(0)}–${persMax.toFixed(0)}%. Yet PureSVD and Item-kNN still lean heavily on popular films (mean popularity percentile ${f2(pu.mean_pop)} and ${f2(kn.mean_pop)}): bias is reduced, not removed.<br><br>
       <b>Sparsity and cold-start.</b> With ${m.sparsity_pct}% of the matrix empty, error grows for thin histories: MF RMSE goes from ${f3(uu['Biased MF (SGD)'][0])} (users with 20–30 ratings) down to ${f3(uu['Biased MF (SGD)'][uu.labels.length - 1])} (> 250). Only ${iu.share[0]}% of test ratings concern movies unseen in training, so item cold-start is discussed rather than stressed — and on those few ratings MF (${f3(iu['Biased MF (SGD)'][0])}) is worse than the plain bias model (${f3(iu['Bias model'][0])}).<br><br>
       <b>Limitations.</b> Single seed, so differences below ≈ 0.002 RMSE should not be over-interpreted; the per-user chronological split still uses other users' later data; MovieLens users are self-selected; unseen films count as irrelevant in the ranking metrics.`;
    $('msCov').textContent = pct1(pu.coverage);
    $('msUsers').textContent = int(m.n_eval_users);
    $('msSpar').textContent = m.sparsity_pct + '%';
    $('msCold').textContent = iu.share[0] + '%';
    Charts.diagnostics();
  }

  /* -------------------------------------------------------------------- tabs */
  const builders = { ratings: buildRatings, catalog: buildCatalog, models: buildModels, tuning: buildTuning,
    recs: buildRecs, embed: buildEmbed, diag: buildDiag };
  const built = {};
  function activate(tab) {
    document.querySelectorAll('.menu button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
    document.querySelectorAll('.tab').forEach((s) => s.classList.toggle('active', s.id === 't-' + tab));
    if (!built[tab]) { built[tab] = true; requestAnimationFrame(() => builders[tab]()); }
    if (location.hash !== '#' + tab) history.replaceState(null, '', '#' + tab);
  }
  $('menu').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) activate(b.dataset.tab); });
  const start = location.hash.slice(1);
  activate(builders[start] ? start : 'ratings');
})();
