'use strict';

const el = id => document.getElementById(id);
const fmt = (n, d = 2) => Number.isFinite(n) ? n.toLocaleString('en-US', {minimumFractionDigits:d,maximumFractionDigits:d}) : '—';
const decimal = n => Number(n.toPrecision(6)).toString();
const make = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
const draw = (tag, attrs, content) => {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content !== undefined) node.textContent = content;
  return node;
};
const palette = ['#8eebed', '#ffca9f', '#a4db9d', '#d1b7ff', '#f0a9b9', '#99c5ff', '#e6dc7d', '#fbbc80'];
const fillOptions = (select, values, label, prior) => {
  select.replaceChildren(...values.map(v => {
    const node = make('option', label(v));
    node.value = v;
    return node;
  }));
  if (values.map(String).includes(String(prior))) select.value = prior;
};
const unique = values => [...new Set(values)];
const numeric = (a,b) => a-b;
const getNumber = id => Number(el(id).value);
const validRow = r => r && Number.isFinite(r.q) && r.q > 0 &&
  typeof r.regime === 'string' && typeof r.method === 'string' &&
  Number.isFinite(r.penalty) && r.penalty >= 0 &&
  Number.isInteger(r.intervals) && r.intervals > 0 &&
  Number.isFinite(r.turnover_pct) && r.turnover_pct >= 0 &&
  Number.isFinite(r.net_rms_bps) && r.net_rms_bps >= 0;

function plot(rows, penalty, budget, colors) {
  const svg = el('frontier');
  const observedMaxX = Math.max(...rows.map(r => r.turnover_pct));
  const observedMaxY = Math.max(...rows.map(r => r.net_rms_bps));
  const xMax = Math.max(observedMaxX * 1.08, 0.01);
  const yMax = Math.max(observedMaxY * 1.08, 0.01);
  const x = v => 66 + (v / xMax) * 470;
  const y = v => 277 - (v / yMax) * 251;
  svg.replaceChildren(
    draw('title', {id:'chart-title'}, 'Risk versus turnover across reported settings'),
    draw('desc', {id:'chart-desc'}, 'Each point is an aggregate method and penalty, not an individual trade or interval. Exact values for the selected penalty are in the table.'),
  );

  for (let i = 0; i <= 4; i++) {
    const a = xMax*i/4, b = yMax*i/4;
    svg.append(
      draw('line',{x1:x(0),x2:x(xMax),y1:y(b),y2:y(b),stroke:'#375269'}),
      draw('text',{x:x(0)-8,y:y(b)+4,'text-anchor':'end',fill:'#b7cadd','font-size':13},fmt(b,2)),
      draw('text',{x:x(a),y:y(0)+22,'text-anchor':'middle',fill:'#b7cadd','font-size':13},fmt(a,2))
    );
  }

  svg.append(
    draw('path',{d:'M 66 26 V 277 H 536',fill:'none',stroke:'#b7cadd'}),
    draw('text',{x:301,y:326,'text-anchor':'middle',fill:'#eaf2fa','font-size':15},'Mean turnover per interval (%)'),
    draw('text',{x:13,y:154,transform:'rotate(-90 13 154)','text-anchor':'middle',fill:'#eaf2fa','font-size':15},'Net RMS (bp)'),
    draw('line',{x1:x(budget),x2:x(budget),y1:26,y2:277,stroke:'#ffca9f','stroke-dasharray':'2 5',opacity:.65,'data-mark':'budget'}),
  );
  let best = Infinity;
  const frontier = [...rows].sort((a,b) => numeric(a.turnover_pct,b.turnover_pct) || numeric(a.net_rms_bps,b.net_rms_bps))
    .filter(r => {
      if (r.net_rms_bps >= best) return false;
      best = r.net_rms_bps;
      return true;
    });
  if (frontier.length > 1) svg.append(draw('polyline',{
    points:frontier.map(r => [x(r.turnover_pct),y(r.net_rms_bps)].join(',')).join(' '),
    fill:'none',stroke:'#b7cadd','stroke-dasharray':'6 5',
  }));
  for (const r of [...rows].sort((a,b) => (a.penalty === penalty) - (b.penalty === penalty))) {
    const c = draw('circle',{
      cx:x(r.turnover_pct),cy:y(r.net_rms_bps),r:r.penalty === penalty ? 7 : 4.5,
      opacity:r.turnover_pct > budget + 1e-10 ? .25 : 1,fill:colors.get(r.method),
      stroke:r.penalty === penalty ? '#fff' : '#142536','stroke-width':r.penalty === penalty ? 1.75 : .65,
      'data-mark':'result',
    });
    c.append(draw('title',{},`${r.method}; penalty ${decimal(r.penalty)}; mean turnover ${fmt(r.turnover_pct)}%; net RMS ${fmt(r.net_rms_bps,3)} bp`));
    svg.append(c);
  }
}

function start(data) {
  if (!data || data.schema_version !== 1 ||
      !Array.isArray(data.rows) || !Array.isArray(data.regimes)) throw new Error('Invalid diagnostics schema');
  const rows = data.rows.filter(validRow);
  if (!rows.length) throw new Error('No aggregate rows');
  const regimes = new Map(data.regimes.filter(r => r && typeof r.id === 'string' && typeof r.label === 'string').map(r => [r.id,r.label]));
  for (const r of rows) if (!regimes.has(r.regime)) regimes.set(r.regime,r.regime);
  const qValues = unique(rows.map(r => r.q)).sort(numeric);
  const colors = new Map(unique(rows.map(r => r.method)).sort().map((method,i) => [method,palette[i%palette.length]]));
  const sample = data.sample || {};
  const sampleText = [];
  if (Number.isInteger(sample.sessions)) sampleText.push(`${fmt(sample.sessions,0)} held-out ${sample.sessions === 1 ? 'session' : 'sessions'}`);
  if (Number.isInteger(sample.intervals)) sampleText.push(`${fmt(sample.intervals,0)} paired intervals in the headline comparison`);
  if (Number.isInteger(sample.interval_seconds)) sampleText.push(`${fmt(sample.interval_seconds,0)}-second intervals`);
  if (typeof sample.window_et === 'string') sampleText.push(`${sample.window_et} ET`);
  el('sample').textContent = sampleText.join(' · ');

  const h = Array.isArray(data.hawkes) ? data.hawkes : [];
  el('hawkes').replaceChildren(...h.filter(r => r && typeof r.model === 'string' && Number.isFinite(r.spectral_radius))
    .map(r => make('li',`${r.model}: fixed radius ${fmt(r.spectral_radius,3)}`)));
  el('notes').replaceChildren(...(Array.isArray(data.notes) ? data.notes.filter(n => typeof n === 'string').map(n => make('li',n)) : []));
  fillOptions(el('aspect'),qValues,q => q.toFixed(2),0.5);

  function selection(resetBudget) {
    const q = getNumber('aspect');
    const qRows = rows.filter(r => r.q === q);
    fillOptions(el('regime'),[...regimes.keys()].filter(k => qRows.some(r => r.regime === k)), k => regimes.get(k), el('regime').value || 'all');
    const view = qRows.filter(r => r.regime === el('regime').value);
    fillOptions(el('penalty'),unique(view.map(r => r.penalty)).sort(numeric),decimal,el('penalty').value || '1');
    const limit = Math.max(...view.map(r => r.turnover_pct));
    el('budget').max = limit || 0;
    el('budget').disabled = limit === 0;
    if (resetBudget) el('budget').value = limit;
    render(view);
  }

  function render(view) {
    const penalty = getNumber('penalty');
    const budget = getNumber('budget');
    el('budget-value').value = `${fmt(budget)}%`;
    const q = getNumber('aspect');
    const actual = view.find(r => Number.isFinite(r.p_over_t))?.p_over_t;
    el('selection').textContent = `${regimes.get(el('regime').value)} · q ${q.toFixed(2)}${Number.isFinite(actual) && Math.abs(actual-q)>1e-6 ? ` (actual p/T ${fmt(actual,4)})` : ''} · penalty ${decimal(penalty)}.`;
    const selected = view.filter(r => r.penalty === penalty).sort((a,b) => numeric(a.net_rms_bps,b.net_rms_bps));
    const under = view.filter(r => r.turnover_pct <= budget + 1e-10).sort((a,b) => numeric(a.net_rms_bps,b.net_rms_bps))[0];
    el('budget-result').textContent = under
      ? `Lowest observed RMS within this budget: ${under.method} at penalty ${decimal(under.penalty)} (${fmt(under.net_rms_bps,3)} bp). Descriptive only.`
      : 'No reported setting falls within this budget.';
    plot(view,penalty,budget,colors);
    el('legend').replaceChildren(...unique(view.map(r => r.method)).sort().map(method => {
      const item = make('li'), symbol = make('b');
      symbol.style.background = colors.get(method);
      item.append(symbol,document.createTextNode(method));
      return item;
    }));
    el('metrics').replaceChildren(...selected.map(r => {
      const tr = make('tr'), th = make('th',r.method);
      th.scope = 'row';
      tr.append(th,...[fmt(r.intervals,0),fmt(r.net_rms_bps,3),fmt(r.turnover_pct,3),fmt(Number.isFinite(r.mp_bulk_fraction) ? 100*r.mp_bulk_fraction : null,1)].map(v => make('td',v)));
      return tr;
    }));
  }

  el('aspect').addEventListener('change',() => selection(true));
  el('regime').addEventListener('change',() => selection(true));
  el('penalty').addEventListener('change',() => selection(false));
  el('budget').addEventListener('input',() => selection(false));
  selection(true);
  el('load-status').hidden = true;
  el('content').hidden = false;
}

fetch('session-diagnostics.json')
  .then(response => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then(start)
  .catch(() => {
    el('load-status').textContent = 'No scored session aggregates are available here yet. The opening-window study is still available from the link above.';
  });
