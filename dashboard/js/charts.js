/* ==========================================================================
   charts.js — Chart.js theme + one builder per chart.
   Every builder reads window.DATA (js/data.js) and draws into a <canvas>.
   ========================================================================== */
(function () {
  'use strict';
  const D = window.DATA;

  /* ---------- palette (kept in sync with css/styles.css) ---------- */
  const CO = {
    text: '#e2e7ee', muted: '#8d99ab', border: '#2c3542', card2: '#232b37',
    teal: '#7ab8ab', blue: '#86a4cc', sand: '#d1b887', rose: '#c89aa4',
    sage: '#a2bb95', lilac: '#a79bc6', slate: '#7f8ca0'
  };
  /* one colour per model, identical in every chart */
  const MODEL_COLORS = {
    'Global mean': CO.slate,
    'Bias model': CO.sand,
    'Item-kNN': CO.blue,
    'Biased MF / SGD': CO.rose,
    'Biased MF (SGD)': CO.rose,
    'Most-Popular': CO.slate,
    'Biased MF (RMSE-tuned)': CO.rose,
    'Biased MF (nDCG-tuned)': CO.lilac,
    'PureSVD': CO.teal
  };
  const GENRE_COLORS = {
    'Drama': '#86a4cc', 'Comedy': '#d1b887', 'Action': '#c89aa4', 'Horror': '#a79bc6',
    'Sci-Fi': '#7ab8ab', 'Romance': '#d9a9b8', 'Thriller': '#d49f7e', 'Animation': '#a2bb95',
    'Documentary': '#c4c78a', 'War': '#9c8f80', 'Other': '#4f5b6c'
  };
  const alpha = (hex, a) => {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
  };

  /* ---------- global Chart.js defaults ---------- */
  Chart.defaults.color = CO.muted;
  Chart.defaults.font.family = '"Segoe UI", system-ui, -apple-system, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.borderColor = CO.border;
  Chart.defaults.plugins.legend.labels.color = CO.text;
  Chart.defaults.plugins.legend.labels.boxWidth = 11;
  Chart.defaults.plugins.legend.labels.boxHeight = 11;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.tooltip.backgroundColor = '#11151b';
  Chart.defaults.plugins.tooltip.borderColor = '#384354';
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.titleColor = CO.text;
  Chart.defaults.plugins.tooltip.bodyColor = CO.text;
  Chart.defaults.plugins.tooltip.padding = 10;

  const GRID = { color: 'rgba(141,153,171,.14)', drawBorder: false };
  const NOGRID = { display: false };
  const axisTitle = (t) => ({ display: true, text: t, color: CO.muted });

  /* small plugin: print the value on top of every bar (when options.plugins.barLabels is set) */
  const barLabels = {
    id: 'barLabels',
    afterDatasetsDraw(chart, _a, opts) {
      if (!opts || !opts.fmt) return;
      const { ctx } = chart;
      ctx.save();
      ctx.fillStyle = CO.text;
      ctx.font = `${opts.size || 10.5}px "Segoe UI", system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      chart.data.datasets.forEach((ds, di) => {
        const meta = chart.getDatasetMeta(di);
        if (meta.hidden) return;
        meta.data.forEach((bar, i) => {
          const v = ds.data[i];
          if (v == null) return;
          ctx.fillText(opts.fmt(v), bar.x, bar.y - 3);
        });
      });
      ctx.restore();
    }
  };
  Chart.register(barLabels);

  const base = (extra) => Object.assign({
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: { x: { grid: GRID }, y: { grid: GRID } }
  }, extra || {});

  const fillGrad = (color, a1, a2) => (c) => {
    const { ctx, chartArea } = c.chart;
    if (!chartArea) return alpha(color, a1);
    const g = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
    g.addColorStop(0, alpha(color, a1)); g.addColorStop(1, alpha(color, a2));
    return g;
  };
  const el = (id) => document.getElementById(id);
  const fmtK = (v) => (v >= 1000 ? v / 1000 + 'k' : v);

  /* ======================== RATINGS TAB ======================== */
  function ratings() {
    const rd = D.rating_dist, n = D.meta.n_ratings;
    new Chart(el('c_rating'), {
      type: 'bar',
      data: { labels: rd.labels.map((l) => l + '★'),
        datasets: [{ data: rd.counts, backgroundColor: alpha(CO.blue, .75), hoverBackgroundColor: CO.blue, borderRadius: 6 }] },
      options: base({
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          label: (c) => c.raw.toLocaleString() + ' ratings (' + (c.raw / n * 100).toFixed(1) + '%)' } } },
        scales: { x: { grid: NOGRID }, y: { grid: GRID, ticks: { callback: (v) => fmtK(v) } } }
      })
    });

    const ot = D.over_time;
    new Chart(el('c_time'), {
      type: 'line',
      data: { labels: ot.labels, datasets: [{ data: ot.counts, borderColor: CO.sand, borderWidth: 2, tension: .3,
        pointRadius: 0, fill: true, backgroundColor: fillGrad(CO.sand, .28, 0) }] },
      options: base({
        scales: { x: { grid: NOGRID, ticks: { maxTicksLimit: 7, maxRotation: 0 } },
          y: { grid: GRID, ticks: { callback: (v) => fmtK(v) } } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => c.raw.toLocaleString() + ' ratings' } } }
      })
    });

    const ua = D.user_activity;
    const labels = ua.bin_edges.slice(0, -1).map((e, i) => e + '–' + ua.bin_edges[i + 1]);
    new Chart(el('c_activity'), {
      type: 'bar',
      data: { labels, datasets: [{ data: ua.hist, backgroundColor: alpha(CO.teal, .72), hoverBackgroundColor: CO.teal, borderRadius: 3 }] },
      options: base({
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          title: (c) => c[0].label + ' ratings', label: (c) => c.raw.toLocaleString() + ' users' } } },
        scales: { x: { grid: NOGRID, ticks: { maxTicksLimit: 8, maxRotation: 0 }, title: axisTitle('ratings per user') },
          y: { grid: GRID, title: axisTitle('users') } }
      })
    });
  }

  /* ======================== CATALOG TAB ======================== */
  function catalog() {
    const lt = D.longtail;
    new Chart(el('c_longtail'), {
      type: 'line',
      data: { datasets: [{ data: lt.rank.map((r, i) => ({ x: r, y: lt.count[i] })), borderColor: CO.sand, borderWidth: 2,
        pointRadius: 0, fill: true, backgroundColor: fillGrad(CO.sand, .25, 0) }] },
      options: base({
        scales: { x: { type: 'logarithmic', grid: NOGRID, title: axisTitle('movies ranked by popularity (log)'),
            ticks: { maxRotation: 0, callback: (v) => ([1, 10, 100, 1000].includes(v) ? v : '') } },
          y: { type: 'logarithmic', grid: GRID, title: axisTitle('ratings (log)'),
            ticks: { callback: (v) => ([1, 10, 100, 1000, 10000].includes(v) ? v.toLocaleString('en-US') : '') } } },
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          title: (c) => 'rank ' + c[0].raw.x, label: (c) => c.raw.y.toLocaleString() + ' ratings' } } }
      })
    });

    const gc = { labels: D.genres_common.labels.slice().reverse(), counts: D.genres_common.counts.slice().reverse() }, n = gc.counts.length;
    new Chart(el('c_gcommon'), {
      type: 'bar',
      data: { labels: gc.labels, datasets: [{ data: gc.counts,
        backgroundColor: gc.counts.map((_, i) => alpha(CO.blue, .9 - .45 * i / (n - 1))), borderRadius: 4 }] },
      options: base({ indexAxis: 'y',
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => c.raw.toLocaleString() + ' movies' } } },
        scales: { x: { grid: GRID }, y: { grid: NOGRID, ticks: { font: { size: 11 } } } } })
    });

    const gm = D.genre_mean;
    new Chart(el('c_gmean'), {
      type: 'bar',
      data: { labels: gm.labels, datasets: [{ data: gm.means,
        backgroundColor: gm.means.map((v) => alpha(v >= gm.overall ? CO.teal : CO.rose, .75)), borderRadius: 4 }] },
      options: base({ indexAxis: 'y',
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          label: (c) => c.raw.toFixed(3) + '★  (' + gm.counts[c.dataIndex].toLocaleString() + ' ratings)' } } },
        scales: { x: { min: 3, max: 4.3, grid: GRID, title: axisTitle('mean rating  (overall ' + gm.overall + ')') },
          y: { grid: NOGRID, ticks: { autoSkip: false, font: { size: 10.5 } } } } })
    });

    new Chart(el('c_cum'), {
      type: 'line',
      data: { datasets: [{ data: [{ x: 0, y: 0 }].concat(lt.rank.map((r, i) => ({ x: r / D.meta.n_movies * 100, y: lt.cum[i] * 100 }))),
        borderColor: CO.teal, borderWidth: 2.2, pointRadius: 0, fill: true, backgroundColor: fillGrad(CO.teal, .25, 0) }] },
      options: base({
        scales: { x: { type: 'linear', min: 0, max: 100, grid: NOGRID, title: axisTitle('% of movies (most → least popular)'),
            ticks: { stepSize: 10, callback: (v) => v + '%' } },
          y: { grid: GRID, min: 0, max: 100, title: axisTitle('% of all ratings'), ticks: { callback: (v) => v + '%' } } },
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          title: (c) => 'top ' + c[0].raw.x.toFixed(1) + '% of movies', label: (c) => c.raw.y.toFixed(1) + '% of ratings' } } }
      })
    });
  }

  /* ======================== MODELS TAB ======================== */
  function models() {
    const rr = D.rating_results;
    new Chart(el('c_rmse'), {
      type: 'bar',
      data: { labels: rr.map((r) => r.name),
        datasets: [
          { label: 'RMSE', data: rr.map((r) => r.rmse), backgroundColor: rr.map((r) => alpha(MODEL_COLORS[r.name], .85)), borderRadius: 5 },
          { label: 'MAE', data: rr.map((r) => r.mae), backgroundColor: rr.map((r) => alpha(MODEL_COLORS[r.name], .42)), borderRadius: 5 }] },
      options: base({
        layout: { padding: { top: 16 } },
        plugins: { legend: { display: false }, barLabels: { fmt: (v) => v.toFixed(3) },
          tooltip: { callbacks: { label: (c) => c.dataset.label + ' ' + c.raw.toFixed(4) } } },
        scales: { x: { grid: NOGRID }, y: { grid: GRID, beginAtZero: true, title: axisTitle('error (stars) — solid = RMSE, light = MAE') } }
      })
    });

    const rk = D.ranking_results;
    new Chart(el('c_rank'), {
      type: 'bar',
      data: { labels: ['Recall@10', 'nDCG@10'],
        datasets: rk.map((r) => ({ label: r.name, data: [r.recall, r.ndcg], backgroundColor: alpha(MODEL_COLORS[r.name], .85), borderRadius: 4 })) },
      options: base({
        layout: { padding: { top: 16 } },
        plugins: { legend: { display: true, position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } },
          barLabels: { fmt: (v) => v.toFixed(3), size: 9.5 },
          tooltip: { callbacks: { label: (c) => c.dataset.label + ': ' + c.raw.toFixed(4) } } },
        scales: { x: { grid: NOGRID }, y: { grid: GRID, beginAtZero: true, title: axisTitle('score (higher is better)') } }
      })
    });
  }

  /* ======================== TUNING TAB ======================== */
  function tuning() {
    const sp = D.sparsity_study;
    new Chart(el('c_sparse'), {
      type: 'line',
      data: { labels: sp.frac.map((f, i) => Math.round(f * 100) + '%'),
        datasets: [{ data: sp.rmse, borderColor: CO.rose, borderWidth: 2.4, tension: .25, pointRadius: 5,
          pointBackgroundColor: CO.rose, pointBorderColor: '#1c232d', pointBorderWidth: 2 }] },
      options: base({
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          title: (c) => c[0].label + ' of history', label: (c) => 'RMSE ' + c.raw.toFixed(4) + '  (' + sp.n[c.dataIndex].toLocaleString() + ' ratings)' } } },
        scales: { x: { grid: NOGRID, title: axisTitle('share of each user\'s (oldest) history used') },
          y: { grid: GRID, title: axisTitle('test RMSE') } }
      })
    });

    const pg = D.puresvd_grid;
    new Chart(el('c_pure'), {
      type: 'line',
      data: { labels: pg.k,
        datasets: [
          { label: 'Recall@10', data: pg.recall, borderColor: CO.teal, backgroundColor: CO.teal, borderWidth: 2.2, tension: .25,
            pointRadius: pg.k.map((k) => (k === pg.best ? 8 : 4)) },
          { label: 'nDCG@10', data: pg.ndcg, borderColor: CO.blue, backgroundColor: CO.blue, borderWidth: 2.2, tension: .25,
            pointRadius: pg.k.map((k) => (k === pg.best ? 8 : 4)) }] },
      options: base({
        plugins: { legend: { display: true, position: 'top' }, tooltip: { callbacks: {
          title: (c) => 'k = ' + c[0].label, label: (c) => c.dataset.label + ' ' + c.raw.toFixed(4) + (pg.k[c.dataIndex] === pg.best ? '  ✓ selected' : '') } } },
        scales: { x: { grid: NOGRID, title: axisTitle('latent factors k') }, y: { grid: GRID, title: axisTitle('validation score') } }
      })
    });
  }

  /* ======================== EMBEDDING ======================== */
  let embChart = null;
  const emb = { model: 'k10', proj: 'tsne' };

  function embPoints(g) {
    const E = D.embedding, xy = E.maps[emb.model][emb.proj];
    const out = [];
    E.items.forEach((it, i) => {
      const inGroup = g === 'Other' ? !E.genres.includes(it.g) : it.g === g;
      if (inGroup) out.push({ x: xy[i][0], y: xy[i][1], t: it.t, pop: it.p });
    });
    return out;
  }
  function embedding() {
    const E = D.embedding;
    const groups = E.genres.concat(['Other']);
    embChart = new Chart(el('c_embed'), {
      type: 'scatter',
      data: { datasets: groups.map((g) => ({
        label: g, data: embPoints(g), backgroundColor: alpha(GENRE_COLORS[g], g === 'Other' ? .45 : .85),
        pointRadius: g === 'Other' ? 2.6 : 3.6, pointHoverRadius: 6 })) },
      options: { responsive: true, maintainAspectRatio: false, animation: { duration: 350 },
        plugins: { legend: { display: false }, tooltip: { callbacks: {
          title: (c) => c[0].raw.t,
          label: (c) => c.dataset.label + ' · ' + c.raw.pop.toLocaleString() + ' ratings' } } },
        scales: { x: { grid: GRID, ticks: { display: false }, title: axisTitle('dimension 1') },
          y: { grid: GRID, ticks: { display: false }, title: axisTitle('dimension 2') } } }
    });
    return { chart: embChart, groups, colors: GENRE_COLORS };
  }
  function embedUpdate(model, proj) {
    if (model) emb.model = model;
    if (proj) emb.proj = proj;
    embChart.data.datasets.forEach((ds) => { ds.data = embPoints(ds.label); });
    embChart.update();
  }

  /* ======================== DIAGNOSTICS ======================== */
  function diagnostics() {
    const pb = D.popularity_bias;
    const names = pb.map((r) => r.model);
    const colors = names.map((n) => alpha(MODEL_COLORS[n], .85));

    new Chart(el('c_cov'), {
      type: 'bar',
      data: { labels: names.map((n) => n.replace(' (', '\n(').split('\n')), datasets: [{ data: pb.map((r) => r.coverage * 100), backgroundColor: colors, borderRadius: 5 }] },
      options: base({
        layout: { padding: { top: 16 } },
        plugins: { legend: { display: false }, barLabels: { fmt: (v) => v.toFixed(1) + '%' },
          tooltip: { callbacks: { label: (c) => c.raw.toFixed(1) + '% of catalogue' } } },
        scales: { x: { grid: NOGRID, ticks: { font: { size: 10.5 } } }, y: { grid: GRID, beginAtZero: true, title: axisTitle('% of catalogue recommended'), ticks: { callback: (v) => v + '%' } } }
      })
    });

    new Chart(el('c_tail'), {
      type: 'bar',
      data: { labels: names.map((n) => n.replace(' (', '\n(').split('\n')),
        datasets: [
          { label: 'from the tail (bottom 80%)', data: pb.map((r) => r.tail), backgroundColor: alpha(CO.sand, .8), borderRadius: 4 },
          { label: 'films with < 50 ratings', data: pb.map((r) => r.lt50), backgroundColor: alpha(CO.rose, .8), borderRadius: 4 }] },
      options: base({
        layout: { padding: { top: 16 } },
        plugins: { legend: { display: true, position: 'top' }, barLabels: { fmt: (v) => (v < 0.05 ? '0' : v.toFixed(0) + '%'), size: 10 },
          tooltip: { callbacks: { label: (c) => c.dataset.label + ': ' + c.raw.toFixed(2) + '%' } } },
        scales: { x: { grid: NOGRID, ticks: { font: { size: 10.5 } } }, y: { grid: GRID, beginAtZero: true, title: axisTitle('% of recommendations'), ticks: { callback: (v) => v + '%' } } }
      })
    });

    const cs = D.coldstart;
    const csChart = (id, t, xTitle) => new Chart(el(id), {
      type: 'bar',
      data: { labels: t.labels, datasets: cs.models.map((m) => ({ label: m, data: t[m], backgroundColor: alpha(MODEL_COLORS[m], .85), borderRadius: 3 })) },
      options: base({
        plugins: { legend: { display: true, position: 'top' }, tooltip: { callbacks: {
          afterTitle: (c) => t.share[c[0].dataIndex].toFixed(1) + '% of test ratings',
          label: (c) => c.dataset.label + ': ' + c.raw.toFixed(4) } } },
        scales: { x: { grid: NOGRID, title: axisTitle(xTitle) }, y: { grid: GRID, min: 0.7, title: axisTitle('test RMSE') } }
      })
    });
    csChart('c_csUser', cs.user, '# ratings of the user (train + val)');
    csChart('c_csItem', cs.item, '# ratings of the movie (train + val)');
  }

  window.Charts = { ratings, catalog, models, tuning, embedding, embedUpdate, diagnostics,
    MODEL_COLORS, GENRE_COLORS, CO, alpha };
})();
