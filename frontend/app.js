// App state, polling loop, rendering and event handlers. All data comes through api.js.
import * as api from './api.js';
import { lineChart, heatmap, barChart, esc, fmtT, fmtNum, colorFor, PRESSURE_SCALE } from './charts.js';
import { Timeline, FaceView, SectionView } from './facesim.js';

const WINDOW_S = 300;
const LEG_COLORS = ['#4C9AFF', '#E3B341', '#3FB27F', '#F0883E'];
const CAT_ORDER = ['process', 'sensor', 'telemetry'];
const CAT_LABEL = { process: 'Process', sensor: 'Sensor', telemetry: 'Telemetry' };
const STATUS_LABEL = { normal: 'Normal', watch: 'Watch', process_alert: 'Process alert', sensor_fault: 'Sensor fault', no_data: 'No data' };
const DEV_SCALE = { min: -40, max: 40, stops: [[0, '#4C9AFF'], [0.5, '#2A3441'], [1, '#E5484D']] };
const AI_SCALE = { min: 0, max: 2, stops: [[0, '#2A3441'], [0.5, '#E3B341'], [1, '#E5484D']] };
const CUSUM_SCALE = { min: 0, max: 2, stops: [[0, '#2A3441'], [0.5, '#E3B341'], [1, '#E5484D']] };   // statistic / h
const YIELD_SCALE = { min: -4, max: 0, stops: [[0, '#2A3441'], [0.5, '#E3B341'], [1, '#E5484D']] };  // log10 P(yield)
const HYP_LABEL = {
  sensor_spike: 'Sensor spike', sensor_stuck: 'Sensor stuck', sensor_dropout: 'Sensor dropout', telemetry_loss: 'Telemetry loss',
  leg_hydraulic_fault: 'Leg hydraulic fault', local_roof_loading: 'Local roof loading', regional_roof_loading: 'Regional roof loading',
};
const RESID_LABEL = {
  own: 'own channel', siblings: 'sibling legs', legpar: 'leg parity', nbpar: 'neighbour parity', blockx: 'adjacent shields',
  flat: 'flat output', jump: 'spike', miss: 'missing', gwmiss: 'gateway missing',
};
const EVENT_BAND = { process: 'var(--alert)', sensor: 'var(--sensor)', telemetry: 'var(--muted)' };
const LIMIT_LABEL = {
  sensor_min_bar: 'Sensor range, minimum', sensor_max_bar: 'Sensor range, maximum', setting_bar: 'Setting pressure',
  high_limit_bar: 'High limit (illustrative)', yield_bar: 'Yield', low_limit_bar: 'Low limit (illustrative)',
};
// [feature key, label, unit multiplier]
const FEATURES = [
  ['pressure_bar', 'Pressure (bar)', 1],
  ['dev_own_bar', 'Deviation from own baseline (bar)', 1],
  ['slope_5_bar_s', '5-s gradient (bar/s)', 1],
  ['slope_30_bar_s', '30-s gradient (bar/s)', 1],
  ['imbalance_frac', 'Leg imbalance (%)', 100],
  ['neighbor_dev_bar', 'Deviation from neighbours (bar)', 1],
  ['roll_std_bar', 'Rolling std (bar)', 1],
  ['missing_frac', 'Missing fraction (%)', 100],
];

const $ = (id) => document.getElementById(id);
const idx = (id) => Number(String(id).slice(1)) - 1;
const sidOf = (i) => 'S' + String(i + 1).padStart(2, '0');
const gwOf = (i) => 'GW-' + String(Math.floor(i / 6) + 1).padStart(2, '0');
const numOf = (id) => { const s = $(id).value.trim(); return s === '' ? NaN : Number(s); };
const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
const kv = (k, v, note = '') => `<div class="kv" title="${esc(note)}"><div class="k">${esc(k)}</div><div class="v num">${esc(v)}</div><div class="q">${esc(note)}</div></div>`;

const S = {
  config: null, state: null, selected: 'S01', running: false, inFlight: false, reqId: 0, timer: null,
  error: null, stale: false, showGT: false, colorBy: 'status', formFilled: false, optN: null, optLegs: null,
  view: 'live', drawerId: null, drawerTimer: null, detail: null, detailJson: '', reveal: false,
  evalData: null, evalLoaded: false, evalBusy: false, evalError: null,
  research: { info: null, cycles: null, roof: null, timer: null, lastT: -1, busy: false },
};
const TL = new Timeline();
let FACE = null, SECTION = null;

// ---------- boot, config, static controls ----------
async function loadConfig() {
  try {
    S.config = await api.getConfig();
  } catch (e) {
    return fail(e);
  }
  buildStatic();
  await fetchState(false);
}

function buildStatic() {
  const c = S.config;
  $('disclaimer').textContent = c.disclaimer;
  $('m-disclaimer').textContent = c.disclaimer;
  $('speed').innerHTML = c.speeds.map((s) => `<option value="${s.steps}">${esc(s.label)} (${s.steps} step${s.steps > 1 ? 's' : ''} per poll)</option>`).join('');
  $('ev-type').innerHTML = CAT_ORDER.map((cat) => `<optgroup label="${CAT_LABEL[cat]}">${c.event_types
    .filter((e) => e.category === cat).map((e) => `<option value="${esc(e.type)}">${esc(e.label)}</option>`).join('')}</optgroup>`).join('');
  const d = c.defaults;
  $('p-seed').value = d.seed;
  $('p-shields').value = d.n_shields;
  $('p-legs').value = d.legs_per_shield;
  $('p-noise').value = d.noise_bar;
  $('p-trend').value = d.load_trend_bar_per_h;
  $('p-weight').value = d.weighting_bar ?? 0;
  validateReset();
  buildShieldOptions(d.n_shields);
  buildLegOptions(d.legs_per_shield);
  S.optN = d.n_shields;
  S.optLegs = d.legs_per_shield;
  onTypeChange();
  if (api.backendMode() === 'wasm') {
    // No server: build the export files in memory (see api.download).
    [['lnk-exp', 'experiment'], ['lnk-tel', 'telemetry']].forEach(([id, kind]) => {
      const a = $(id);
      a.removeAttribute('download');
      a.href = '#';
      a.addEventListener('click', (e) => {
        e.preventDefault();
        api.download(kind).catch((err) => fail(err));
      });
    });
  } else {
    $('lnk-exp').href = api.exportExperimentUrl;
    $('lnk-tel').href = api.exportTelemetryUrl;
  }
  $('m-area').textContent = c.piston_area_m2;
  $('m-ex').textContent = fmtNum((300 * 1e5 * c.piston_area_m2) / 1e6, 2);
  $('m-limits').innerHTML = `<thead><tr><th>Limit</th><th class="n">Value</th></tr></thead><tbody>${Object.entries(c.limits)
    .map(([k, v]) => `<tr><td>${esc(LIMIT_LABEL[k] || k)}</td><td class="n">${v} bar</td></tr>`).join('')}</tbody>`;
}

function fillReset(sim) {
  $('p-seed').value = sim.seed;
  $('p-shields').value = sim.n_shields;
  $('p-legs').value = sim.legs_per_shield;
  $('p-noise').value = sim.noise_bar;
  $('p-trend').value = sim.load_trend_bar_per_h;
  $('p-weight').value = sim.weighting_bar ?? 0;
  validateReset();
}

function readReset() {
  const r = S.config.ranges;
  const v = {
    seed: numOf('p-seed'), n_shields: numOf('p-shields'), legs_per_shield: numOf('p-legs'),
    noise_bar: numOf('p-noise'), load_trend_bar_per_h: numOf('p-trend'), weighting_bar: numOf('p-weight'),
  };
  const errs = [];
  if (!Number.isInteger(v.seed)) errs.push('Seed must be a whole number.');
  if (!Number.isInteger(v.n_shields) || v.n_shields < r.n_shields[0] || v.n_shields > r.n_shields[1]) errs.push(`Shields must be a whole number from ${r.n_shields[0]} to ${r.n_shields[1]}.`);
  if (![2, 4].includes(v.legs_per_shield)) errs.push('Legs per shield must be 2 or 4.');
  if (!(v.noise_bar >= r.noise_bar[0] && v.noise_bar <= r.noise_bar[1])) errs.push(`Sensor noise must be between ${r.noise_bar[0]} and ${r.noise_bar[1]} bar.`);
  if (!(v.load_trend_bar_per_h >= r.load_trend_bar_per_h[0] && v.load_trend_bar_per_h <= r.load_trend_bar_per_h[1])) {
    errs.push(`Roof-load trend must be between ${r.load_trend_bar_per_h[0]} and ${r.load_trend_bar_per_h[1]} bar/h.`);
  }
  const wr = r.weighting_bar || [0, 80];
  if (!(v.weighting_bar >= wr[0] && v.weighting_bar <= wr[1])) errs.push(`Periodic weighting must be between ${wr[0]} and ${wr[1]} bar.`);
  return { v, errs };
}

function validateReset() {
  const { errs } = readReset();
  $('p-msg').textContent = errs.join(' ');
  $('btn-reset').disabled = errs.length > 0 || !S.config;
}

async function doReset() {
  const { v, errs } = readReset();
  if (errs.length) return validateReset();
  pause();
  try {
    await api.resetSim(v);
    $('p-msg').textContent = '';
    S.research.lastT = -1;
    if (idx(S.selected) >= v.n_shields) S.selected = 'S01';
    await fetchState(false);
  } catch (e) {
    if (e.status === 422) $('p-msg').textContent = e.message;
    else fail(e);
  }
}

// ---------- polling loop and error handling ----------
const speedSteps = () => Number($('speed').value) || 1;

function start() {
  if (!S.config || !S.state) return;
  clearError();
  S.running = true;
  clearInterval(S.timer);
  S.timer = setInterval(tick, S.config.poll_ms);
  renderChips();
}

function pause() {
  S.running = false;
  clearInterval(S.timer);
  S.timer = null;
  renderChips();
}

async function tick() {
  if (!S.running || S.inFlight) return;
  S.inFlight = true;
  try {
    await fetchState(true, speedSteps());
  } finally {
    S.inFlight = false;
  }
}

async function step() {
  if (S.running || S.inFlight || !S.config) return;
  S.inFlight = true;
  try {
    await fetchState(true, 1);
  } finally {
    S.inFlight = false;
  }
}

// reqId makes sure only the newest response is applied (e.g. after a shield change).
async function fetchState(advance, steps = 1) {
  const my = ++S.reqId;
  try {
    const st = advance
      ? await api.stepSim({ steps, shield: S.selected, window_s: WINDOW_S })
      : await api.getState(S.selected, WINDOW_S);
    if (my !== S.reqId) return;
    S.state = st;
    S.stale = false;
    clearError();
    render();
  } catch (e) {
    if (my !== S.reqId) return;
    fail(e);
  }
}

function fail(e) {
  pause();
  S.stale = true;
  S.error = e && e.message ? e.message : String(e);
  $('err-text').textContent = S.state
    ? `Backend error: ${S.error}. Simulation paused; figures below are the last good state.`
    : api.backendMode() === 'wasm'
      ? `In-browser backend error: ${S.error}. Reload the page to try again.`
      : `Backend error: ${S.error}. No data loaded. Start the backend with: python run.py`;
  $('err-banner').classList.remove('hidden');
  renderChips();
}

function clearError() {
  S.error = null;
  $('err-banner').classList.add('hidden');
}

function retry() {
  clearError();
  if (!S.config) loadConfig();
  else fetchState(false);
}

// ---------- chips and render ----------
function renderChips() {
  const st = S.state, sim = st ? st.sim : null;
  const src = $('chip-source');
  src.textContent = 'Data source: SIMULATED';
  src.title = 'All telemetry comes from the built-in simulator; no physical sensors are connected.';
  $('chip-time').textContent = `Sim time ${sim ? fmtT(sim.t) : '—'}${S.stale && st ? ' (last known)' : ''}`;
  const run = $('chip-run');
  if (S.running) { run.textContent = 'Running'; run.className = 'chip run'; }
  else if (S.error) { run.textContent = 'Paused (error)'; run.className = 'chip err'; }
  else { run.textContent = 'Paused'; run.className = 'chip'; }
  const meth = st && st.research ? st.research.method : null;
  $('chip-method').textContent = meth === 'mineshield_plus' ? 'Detector: MineShield+ (Kalman–CUSUM–FDR)' : `Detector: ${meth || 'hybrid'}`;
  const m = sim ? sim.model : null;
  $('chip-model').textContent = `Model: ${m ? `${m.name} · ${m.status}` : '—'}`;
  const a = st ? st.counts.active_alerts : null;
  $('chip-alerts').textContent = `Active alerts ${a == null ? '—' : a}`;
  $('chip-model').className = 'chip';
  $('chip-alerts').className = `chip${a ? ' err' : ''}`;
  const b = $('btn-run');
  b.textContent = S.running ? 'Pause' : 'Start';
  b.setAttribute('aria-pressed', String(S.running));
  b.disabled = !S.state;
  $('btn-step').disabled = S.running || !S.state;
  $('btn-inject').disabled = !S.state;
}

function render() {
  if (!S.state) return;
  if (!S.formFilled) { fillReset(S.state.sim); S.formFilled = true; }
  TL.push(S.state, S.running, S.config ? S.config.poll_ms : 500);
  syncOptions();
  renderChips();
  renderFace();
  renderLegend();
  renderShield();
  renderHeat();
  renderKpis();
  renderFdr();
  renderHealth();
  renderAlerts();
  renderDevices();
  renderGT();
  if (S.view === 'research') maybeRefreshResearch();
}

// ---------- live animation (canvas) ----------
function initSim() {
  FACE = new FaceView($('face-canvas'), TL, { onSelect: selectShield });
  SECTION = new SectionView($('section-canvas'), TL);
  const stops = Array.from({ length: 24 }, (_, k) => `<i style="background:${colorFor(PRESSURE_SCALE, (k + 0.5) * 420 / 24)}"></i>`).join('');
  $('sim-legend').innerHTML = `<span>0</span><span class="ramp">${stops}</span><span>420 bar</span>
    <span><i class="sw" style="background:#E5484D"></i>process alert</span><span><i class="sw" style="background:#4C9AFF"></i>sensor</span>
    <span><i class="sw" style="background:rgba(227,179,65,0.8)"></i>forecast weighting</span>`;
}

function kpi(k, v, unit = '', cls = '', title = '') {
  return `<div class="kpi" title="${esc(title)}"><div class="k">${esc(k)}</div><div class="v ${cls}">${v}${unit ? `<small>${esc(unit)}</small>` : ''}</div></div>`;
}

function renderKpis() {
  const st = S.state, g = st.geometry || {}, r = st.research;
  const means = st.shields.map((s) => s.mean_bar).filter((v) => v != null);
  const faceMean = means.length ? means.reduce((a, b) => a + b, 0) / means.length : null;
  const ret = g.retreat_m && g.retreat_m.length ? g.retreat_m.reduce((a, b) => a + b, 0) / g.retreat_m.length : null;
  let maxY = null;
  if (r && r.yield) r.yield.forEach((y) => { if (y && (maxY == null || y.p > maxY.p)) maxY = y; });
  const loaded = st.shields.filter((s) => s.state === 'loaded').length;
  $('sim-kpis').innerHTML = [
    kpi('Face mean', fmtNum(faceMean, 0), 'bar', '', 'Mean of all valid leg pressures'),
    kpi('Retreat', fmtNum(ret, 1), 'm', '', 'Mean face advance since the start of the run'),
    kpi('Loaded supports', `${loaded}/${st.shields.length}`, '', '', 'Supports carrying the roof (not advancing or setting)'),
    kpi('Weighting', fmtNum(g.weighting_bar, 0), 'bar', '', 'Amplitude of periodic main-roof weighting (simulator setting)'),
    kpi('CUSUM h', r ? fmtNum(r.h, 1) : '—', '', '', 'Calibrated CUSUM threshold'),
    kpi('FDR rejections', r ? `${r.n_rejected}/${r.n_active}` : '—', '', r && r.n_rejected ? 'bad' : 'good', 'Channels rejected by Benjamini–Hochberg at the configured alpha'),
    kpi('Max P(yield, 10 min)', maxY ? fmtP(maxY.p) : '—', '', maxY && maxY.p > 0.1 ? 'bad' : maxY && maxY.p > 0.01 ? 'warn' : 'good', maxY ? `${maxY.channel}` : ''),
    kpi('Cycles analysed', r && r.cycles ? r.cycles.n_cycles : '—', '', '', 'Completed support cycles (functional data analysis)'),
  ].join('');
}

const fmtP = (p) => (p == null ? '—' : p < 1e-4 ? '<0.0001' : p < 0.01 ? p.toFixed(4) : p.toFixed(3));

function channelIndex(st) {
  const ids = [];
  st.shields.forEach((s) => s.legs.forEach((l) => ids.push(l.channel)));
  return ids;
}

function renderFdr() {
  const st = S.state, r = st.research, el = $('chart-fdr');
  if (!r) { el.innerHTML = '<p class="empty">Research layer not enabled.</p>'; return; }
  const ids = channelIndex(st), m = ids.length;
  const W = el.clientWidth || 500, H = 230, mL = 44, mR = 10, mT = 14, mB = 34;
  const pw = W - mL - mR, ph = H - mT - mB;
  const nl = r.pval.map((p) => (p == null ? null : -Math.log10(Math.max(p, 1e-12))));
  const ymax = Math.max(6, ...nl.filter((v) => v != null)) * 1.05;
  const Y = (v) => mT + ph - (v / ymax) * ph;
  const bw = pw / m;
  const alpha = r.fdr_alpha || 0.0005;
  // BH: rank sorted p-values; cutoff is the largest p(k) <= alpha*k/m
  const ps = r.pval.map((p, i) => ({ p, i })).filter((x) => x.p != null).sort((a, b) => a.p - b.p);
  let cut = null;
  ps.forEach((x, k) => { if (x.p <= (alpha * (k + 1)) / ps.length) cut = x.p; });
  const p = [];
  [0, 2, 4, 6, 8, 10, 12].filter((v) => v <= ymax).forEach((v) => p.push(`<line class="c-grid" x1="${mL}" x2="${mL + pw}" y1="${Y(v)}" y2="${Y(v)}"/>`,
    `<text class="c-txt" x="${mL - 6}" y="${Y(v) + 3}" text-anchor="end">${v}</text>`));
  nl.forEach((v, i) => {
    if (v == null) return;
    const rej = r.pval[i] != null && cut != null && r.pval[i] <= cut;
    const sel = ids[i].startsWith(S.selected + '-');
    const c = rej ? '#E5484D' : sel ? '#E3B341' : '#3A4757';
    p.push(`<rect x="${mL + i * bw + bw * 0.15}" y="${Y(v)}" width="${Math.max(1, bw * 0.7)}" height="${mT + ph - Y(v)}" style="fill:${c}"><title>${esc(ids[i])}: p = ${fmtP(r.pval[i])}${rej ? ' · rejected' : ''}</title></rect>`);
  });
  const bonf = -Math.log10(alpha / m);
  if (bonf <= ymax) p.push(`<line class="c-hline" x1="${mL}" x2="${mL + pw}" y1="${Y(bonf)}" y2="${Y(bonf)}" style="stroke:#E3B341" stroke-dasharray="5 4"/>`,
    `<text class="c-hl-label" x="${mL + pw - 4}" y="${Y(bonf) - 4}" text-anchor="end" style="fill:#E3B341">α/m (most strict BH cut-off)</text>`);
  if (cut != null) {
    const yc = Math.min(-Math.log10(cut), ymax);
    p.push(`<line class="c-hline" x1="${mL}" x2="${mL + pw}" y1="${Y(yc)}" y2="${Y(yc)}" style="stroke:#E5484D"/>`,
      `<text class="c-hl-label" x="${mL + 4}" y="${Y(yc) - 4}" style="fill:#E5484D">BH cut-off now</text>`);
  }
  const step = Math.max(1, Math.ceil(m / 12));
  ids.forEach((id, i) => { if (i % step === 0) p.push(`<text class="c-txt" x="${mL + (i + 0.5) * bw}" y="${H - 18}" text-anchor="middle">${esc(id.split('-')[0])}</text>`); });
  p.push(`<text class="c-txt" x="4" y="10">−log₁₀ p</text>`, `<text class="c-txt" x="${mL + pw}" y="${H - 4}" text-anchor="end">channel</text>`);
  el.innerHTML = `<svg class="chart-svg" width="100%" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Conformal p-values per channel">${p.join('')}</svg>`;
  $('fdr-sub').textContent = `Conformal p-value of each leg's CUSUM statistic; Benjamini–Hochberg at α = ${alpha} across ${m} channels. `
    + `${r.n_rejected} rejected now.`;
}

function renderHealth() {
  const st = S.state, r = st.research, box = $('health');
  if (!r) { box.innerHTML = '<p class="empty">Research layer not enabled.</p>'; return; }
  const ids = channelIndex(st);
  // leak: top channels by z
  const leaks = ids.map((id, i) => ({ id, k: r.leak_k[i], z: r.leak_z[i] })).filter((x) => x.z != null)
    .sort((a, b) => b.z - a.z).slice(0, 5);
  const ys = st.shields.map((s, i) => ({ id: s.id, y: r.yield[i] })).filter((x) => x.y).sort((a, b) => b.y.p - a.y.p).slice(0, 5);
  const zc = (z) => (z > 6 ? 'var(--alert)' : z > 3 ? 'var(--watch)' : 'var(--teal)');
  const pc = (p) => (p > 0.1 ? 'var(--alert)' : p > 0.01 ? 'var(--watch)' : 'var(--teal)');
  box.innerHTML = `<div class="health-group"><div class="health-head"><span>Leg</span><span>Leak evidence (z)</span><span style="text-align:right">k ·10⁻⁴/s</span></div>
    ${leaks.length ? leaks.map((x) => `<div class="health-row" title="${esc(x.id)}: leak z = ${fmtNum(x.z, 1)}"><span class="id">${esc(x.id)}</span>
      <span class="meter"><i style="width:${Math.min(100, Math.max(2, (x.z / 10) * 100))}%;--c:${zc(x.z)}"></i></span><span class="val">${fmtNum((x.k || 0) * 1e4, 2)}</span></div>`).join('')
    : '<p class="empty">Waiting for loaded phases.</p>'}</div>
    <div class="health-group"><div class="health-head"><span>Shield</span><span>P(reach yield in ${Math.round((r.yield_horizon_s || 600) / 60)} min)</span><span style="text-align:right">drift</span></div>
    ${ys.length ? ys.map((x) => `<div class="health-row" title="${esc(x.y.channel)} · ${fmtNum(x.y.distance_bar, 0)} bar below yield${x.y.expected_s ? ` · expected ${fmtNum(x.y.expected_s / 60, 0)} min` : ''}">
      <span class="id">${esc(x.id)}</span><span class="meter"><i style="width:${Math.min(100, Math.max(2, ((Math.log10(Math.max(x.y.p, 1e-4)) + 4) / 4) * 100))}%;--c:${pc(x.y.p)}"></i></span>
      <span class="val">${fmtP(x.y.p)}</span></div>`).join('')
    : '<p class="empty">Needs 2 min of loaded data.</p>'}</div>
    <p class="hint" style="margin-top:8px">Bars: leak z on a 0–10 scale; yield probability on a log scale from 10⁻⁴ to 1. The yield probability is the chance of reaching the yield-valve pressure, not a roof-failure probability.</p>`;
}

function disposeCharts(root) {
  root.querySelectorAll('.chart').forEach((el) => el._ro && el._ro.disconnect());
}

// ---------- face tiles, legend, shield charts, heatmap ----------
function ensureTiles(n) {
  const box = $('face-tiles');
  if (box.childElementCount === n) return;
  box.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const b = document.createElement('button');
    b.className = 'tile';
    b.dataset.id = sidOf(i);
    b.innerHTML = '<div class="id"></div><div class="mean">—</div><div class="st">—</div>';
    b.querySelector('.id').textContent = sidOf(i);
    b.addEventListener('click', () => selectShield(b.dataset.id));
    box.appendChild(b);
  }
}

function renderFace() {
  const st = S.state;
  ensureTiles(st.shields.length);
  const tiles = $('face-tiles').children;
  st.shields.forEach((s, i) => {
    const b = tiles[i];
    let cls = `tile is-${s.status}`;
    if (s.status === 'no_data') cls += ' nodata';
    if (s.id === S.selected) cls += ' sel';
    if (b.className !== cls) b.className = cls;
    let style = '';
    if (S.colorBy === 'dev') style = `--c:${s.deviation_bar == null ? 'var(--nodata)' : colorFor(DEV_SCALE, s.deviation_bar)};--tint:40%`;
    else if (S.colorBy === 'ai') style = `--c:${s.ai_score == null ? 'var(--nodata)' : colorFor(AI_SCALE, s.ai_score)};--tint:40%`;
    else if (S.colorBy === 'cusum' && st.research) {
      const L = s.legs.length, vals = st.research.stat.slice(i * L, (i + 1) * L).filter((v) => v != null);
      style = `--c:${vals.length ? colorFor(CUSUM_SCALE, Math.max(...vals) / st.research.h) : 'var(--nodata)'};--tint:40%`;
    } else if (S.colorBy === 'yield' && st.research) {
      const y = st.research.yield[i];
      style = `--c:${y ? colorFor(YIELD_SCALE, Math.log10(Math.max(y.p, 1e-4))) : 'var(--nodata)'};--tint:40%`;
    }
    if (b.getAttribute('style') !== style) b.setAttribute('style', style);
    b.setAttribute('aria-pressed', String(s.id === S.selected));
    b.title = `${s.id}: ${STATUS_LABEL[s.status]}, ${s.state}. ${s.ai_score == null ? 'No AI score' : `AI score ${s.ai_score} (1.0 = alert threshold)`}`;
    b.querySelector('.mean').textContent = s.mean_bar == null ? '—' : `${fmtNum(s.mean_bar, 0)} bar`;
    b.querySelector('.st').textContent = s.state;
  });
}

function renderLegend() {
  const L = $('face-legend');
  if (L.dataset.key === S.colorBy) return;
  L.dataset.key = S.colorBy;
  if (S.colorBy === 'status') {
    L.innerHTML = Object.entries(STATUS_LABEL).map(([k, v]) => `<span class="is-${k}"><i${k === 'no_data' ? ' class="nodata"' : ''}></i>${esc(v)}</span>`).join('');
  } else if (S.colorBy === 'dev') {
    L.innerHTML = [-40, -20, 0, 20, 40].map((v) => `<span><i style="--c:${colorFor(DEV_SCALE, v)}"></i>${v > 0 ? '+' : ''}${v} bar</span>`).join('')
      + '<span>vs median of loaded shields</span>';
  } else if (S.colorBy === 'cusum') {
    L.innerHTML = [[0, '0'], [0.5, '½ h'], [1, 'h (alarm)'], [2, '2 h or more']]
      .map(([v, t]) => `<span><i style="--c:${colorFor(CUSUM_SCALE, v)}"></i>${esc(t)}</span>`).join('') + '<span>max over legs</span>';
  } else if (S.colorBy === 'yield') {
    L.innerHTML = [[-4, '≤10⁻⁴'], [-2, '10⁻²'], [-1, '10⁻¹'], [0, '1']]
      .map(([v, t]) => `<span><i style="--c:${colorFor(YIELD_SCALE, v)}"></i>${esc(t)}</span>`).join('') + '<span>P(reach yield in 10 min)</span>';
  } else {
    L.innerHTML = [[0, '0'], [0.8, '0.8 watch'], [1, '1.0 alert threshold'], [2, '2.0 or more']]
      .map(([v, t]) => `<span><i style="--c:${colorFor(AI_SCALE, v)}"></i>${esc(t)}</span>`).join('');
  }
}

function stateSegments(ser) {
  const segs = [];
  let cur = null;
  ser.t.forEach((t, k) => {
    const s = ser.state[k];
    if (s === 'loaded') { cur = null; return; }
    if (cur && cur.state === s) { cur.t1 = t + 1; return; }
    cur = { t0: t, t1: t + 1, state: s };
    segs.push(cur);
  });
  return segs;
}

function renderShield() {
  const st = S.state, ser = st.series, L = S.config.limits;
  const sh = st.shields.find((s) => s.id === S.selected) || st.shields[0];
  $('shield-title').textContent = `Shield ${S.selected} — leg pressures`;
  const names = Object.keys(ser.channels);
  const segs = stateSegments(ser);
  const bands = S.showGT ? st.events.filter((e) => e.shields.includes(S.selected)).map((e) => ({
    t0: e.onset_t, t1: e.end_t, color: EVENT_BAND[e.category] || 'var(--muted)', label: e.id,
  })) : [];
  const lvl = st.research && st.research.series ? st.research.series.level : null;
  const lvlSeries = lvl ? names.filter((n) => lvl[n]).map((n, k) => ({ name: `${n.split('-')[1]} model level`, values: lvl[n], color: LEG_COLORS[k % LEG_COLORS.length], unit: 'bar', dash: '4 3', thin: true })) : [];
  $('section-id').textContent = S.selected;
  if (SECTION) SECTION.selected = S.selected;
  if (FACE) FACE.selected = S.selected;
  lineChart($('chart-legs'), {
    t: ser.t,
    series: names.map((n, k) => ({ name: n, values: ser.channels[n], color: LEG_COLORS[k % LEG_COLORS.length], unit: 'bar' })).concat(lvlSeries),
    yLabel: 'bar', unit: 'bar', height: 250, states: ser.state, stateBands: segs, bands,
    hLines: [
      { y: L.high_limit_bar, label: 'High limit (illustrative)', color: 'var(--alert)', dash: '6 4' },
      { y: L.setting_bar, label: 'Setting pressure', color: 'var(--muted)', dash: '2 3' },
    ],
    title: `Leg pressures of ${S.selected}`,
  });
  const rs = st.research && st.research.series;
  if (rs) {
    const cn = Object.keys(rs.stat);
    lineChart($('chart-cusum'), {
      t: rs.t,
      series: cn.map((n, k) => ({ name: n, values: rs.stat[n], color: LEG_COLORS[k % LEG_COLORS.length], unit: '' })),
      yLabel: 'g', yMin: 0, height: 150, decimals: 1,
      hLines: [{ y: st.research.h, label: `h = ${fmtNum(st.research.h, 1)}`, color: 'var(--alert)', dash: '4 3' }],
      title: `CUSUM statistic of ${S.selected}`,
    });
  } else $('chart-cusum').innerHTML = '<p class="empty">Research layer not enabled.</p>';
  lineChart($('chart-ai'), {
    t: ser.t,
    series: [{ name: 'AI score (max over legs)', values: ser.ai_score, color: '#4C9AFF', unit: '' }],
    yLabel: 'score', yMin: 0, height: 150, states: ser.state, stateBands: segs,
    hLines: [{ y: 1.0, label: 'Alert threshold (1.0)', color: 'var(--alert)', dash: '4 3' }],
    title: `AI score of ${S.selected}`,
  });
  const cells = sh.legs.map((x) => kv(x.channel, x.value == null ? '—' : `${fmtNum(x.value, 1)} bar`, x.quality === 'ok' ? 'quality ok' : `quality ${x.quality}`));
  cells.push(kv('Status', STATUS_LABEL[sh.status], 'precedence: no data > sensor fault > process alert > watch > normal'));
  cells.push(kv('Mean of valid legs', sh.mean_bar == null ? '—' : `${fmtNum(sh.mean_bar, 1)} bar`, 'mean of valid legs'));
  cells.push(kv('Force (illustrative)', sh.force_MN == null ? '—' : `${fmtNum(sh.force_MN, 2)} MN`, 'F = P × A, piston area from config'));
  cells.push(kv('Deviation', sh.deviation_bar == null ? '—' : `${sh.deviation_bar > 0 ? '+' : ''}${fmtNum(sh.deviation_bar, 1)} bar`, 'shield mean minus median mean of loaded shields'));
  cells.push(kv('State', sh.state, `${sh.time_in_state_s} s in this state`));
  cells.push(kv('AI score', sh.ai_score == null ? '—' : fmtNum(sh.ai_score, 2), '1.0 = calibrated alert threshold; — when not loaded or no valid data'));
  $('readout').innerHTML = cells.join('');
}

function renderHeat() {
  const hm = S.state.heatmap;
  heatmap($('chart-heat'), {
    rows: hm.t, cols: hm.shields, values: hm.values, colorScale: PRESSURE_SCALE, selected: S.selected,
    onColClick: selectShield, height: 230, legendLabel: 'Shield mean (bar)',
  });
}

function selectShield(id) {
  if (!id || id === S.selected) return;
  S.selected = id;
  $('ev-shield').value = id;
  updateScope();
  if (S.state) renderFace();
  if (FACE) FACE.selected = id;
  if (SECTION) SECTION.selected = id;
  $('section-id').textContent = id;
  fetchState(false);
}

function syncOptions() {
  const sim = S.state.sim;
  if (S.optN !== sim.n_shields) { S.optN = sim.n_shields; buildShieldOptions(sim.n_shields); }
  if (S.optLegs !== sim.legs_per_shield) { S.optLegs = sim.legs_per_shield; buildLegOptions(sim.legs_per_shield); }
}

function buildShieldOptions(n) {
  const sel = $('ev-shield'), cur = sel.value;
  sel.innerHTML = Array.from({ length: n }, (_, i) => `<option value="${sidOf(i)}">${sidOf(i)}</option>`).join('');
  sel.value = cur && idx(cur) < n ? cur : S.selected;
  updateScope();
}

function buildLegOptions(legs) {
  const sel = $('ev-leg'), cur = sel.value;
  sel.innerHTML = Array.from({ length: legs }, (_, l) => `<option value="${l + 1}">Leg L${l + 1}</option>`).join('');
  sel.value = cur && Number(cur) <= legs ? cur : '1';
}

// ---------- alerts, devices, ground truth ----------
function renderAlerts() {
  const st = S.state, box = $('alerts-list');
  const active = document.activeElement;
  const focusId = active && box.contains(active) ? active.dataset.id : null;
  if (!st.alerts.length) {
    box.innerHTML = `<p class="empty">No alerts. The detector is processing ${st.counts.channels_monitored} channels.</p>`;
    return;
  }
  box.innerHTML = st.alerts.map((a) => `
    <button class="alert-row${a.active ? '' : ' closed'}" data-id="${esc(a.id)}">
      <span class="sev sev-${esc(a.severity)}"></span>
      <span>
        <div class="title">${esc(a.id)} · ${esc(a.title)}</div>
        <div class="meta">
          <span class="pill cat-${esc(a.category)}">${esc(a.category)}</span>
          <span class="num">${esc(a.shields.join(', '))}</span>
          <span title="Prioritisation score 0–100, not a probability">priority <b class="num">${a.priority}</b></span>
          <span class="num">opened ${fmtT(a.opened_t)}</span>
          <span class="status-txt">${a.active ? 'active' : 'closed'}</span>
        </div>
        ${a.hypothesis ? `<div class="iso">Isolated: ${esc(HYP_LABEL[a.hypothesis] || a.hypothesis)}</div>` : ''}
      </span>
    </button>`).join('');
  if (focusId) {
    const again = box.querySelector(`[data-id="${CSS.escape(focusId)}"]`);
    if (again) again.focus();
  }
}

function renderDevices() {
  const rows = S.state.devices.map((d) => `
    <tr>
      <td class="num">${esc(d.id)}</td>
      <td class="num">${esc(d.shields[0])}–${esc(d.shields[d.shields.length - 1])}</td>
      <td><span class="pill is-${esc(d.status)}">${esc(d.status)}</span></td>
      <td class="n">${fmtNum(d.age_s, 0)} s</td>
      <td class="n">${d.missing}</td>
      <td class="n">${d.invalid}</td>
      <td class="n">${fmtNum(d.throughput_rps, 0)}/s</td>
    </tr>`).join('');
  $('devices-tbl').innerHTML = `<thead><tr><th>Device</th><th>Shields</th><th>Status</th><th class="n" title="Data age: time since the last valid reading">Age</th>
    <th class="n" title="Missing readings (cumulative)">Miss.</th><th class="n" title="Invalid readings (cumulative)">Inv.</th>
    <th class="n" title="Valid readings per second over the last 10 s">Rate</th></tr></thead><tbody>${rows}</tbody>`;
}

function renderGT() {
  const ev = S.state.events;
  if (!ev.length) { $('gt-list').innerHTML = '<p class="empty">No injected events.</p>'; return; }
  $('gt-list').innerHTML = `<div class="scroll"><table class="tbl"><thead><tr><th>ID</th><th>Type</th><th>Shields</th>
    <th class="n">Onset</th><th class="n">End</th><th class="n">Magnitude</th><th>State</th></tr></thead><tbody>${ev.map((e) => `
    <tr>
      <td class="num">${esc(e.id)}</td>
      <td>${esc(e.label)}</td>
      <td class="num">${esc(e.shields.join(', '))}</td>
      <td class="n">${fmtT(e.onset_t)}</td>
      <td class="n">${fmtT(e.end_t)}</td>
      <td class="n">${e.magnitude == null ? '—' : `${fmtNum(e.magnitude, 1)} ${esc(e.magnitude_unit || '')}`}</td>
      <td>${e.active ? 'active' : 'ended'}</td>
    </tr>`).join('')}</tbody></table></div>`;
}

// ---------- inject event ----------
function currentType() {
  if (!S.config) return null;
  return S.config.event_types.find((e) => e.type === $('ev-type').value) || null;
}

function onTypeChange() {
  const t = currentType();
  if (!t) return;
  $('ev-mag-wrap').classList.toggle('hidden', t.default_magnitude == null);
  $('ev-mag').value = t.default_magnitude == null ? '' : t.default_magnitude;
  $('ev-mag-unit').textContent = t.magnitude_unit ? `(${t.magnitude_unit})` : '';
  $('ev-dur').value = t.default_duration_s;
  // A sensor spike is a single-sample fault; the simulator fixes its duration at one sample.
  const single = t.type === 'sensor_spike';
  $('ev-dur').disabled = single;
  $('ev-dur').title = single ? 'A sensor spike lasts exactly one sample (1 s)' : '';
  $('ev-leg-wrap').classList.toggle('hidden', t.scope !== 'channel');
  updateScope();
}

function updateScope() {
  const t = currentType();
  if (!t || !S.config) return;
  const i = idx($('ev-shield').value || S.selected);
  const n = S.optN ?? S.config.defaults.n_shields;
  const leg = $('ev-leg').value || '1';
  let text;
  if (t.scope === 'shield') text = `Affects ${sidOf(i)} (all legs)`;
  else if (t.scope === 'channel') text = `Affects ${sidOf(i)}-L${leg} only`;
  else if (t.scope === 'block') text = `Affects ${sidOf(Math.max(0, i - 2))}–${sidOf(Math.min(n - 1, i + 2))} (block ±2)`;
  else {
    const g = Math.floor(i / 6) * 6;
    text = `Affects every shield on ${gwOf(i)} (${sidOf(g)}–${sidOf(Math.min(n - 1, g + 5))})`;
  }
  $('ev-scope').textContent = text;
}

async function doInject() {
  const t = currentType(), msg = $('ev-msg');
  const fail1 = (text) => { msg.className = 'small msg-err'; msg.textContent = text; };
  if (!t) return fail1('Choose an event type.');
  const body = { type: t.type, shield: $('ev-shield').value };
  if (t.scope === 'channel') body.leg = Number($('ev-leg').value);
  if (t.default_magnitude != null) {
    const m = numOf('ev-mag');
    if (!Number.isFinite(m)) return fail1('Enter a magnitude.');
    body.magnitude = m;
  }
  const d = numOf('ev-dur');
  if (!(d >= 1)) return fail1('Duration must be at least 1 s.');
  body.duration_s = d;
  $('btn-inject').disabled = true;
  try {
    const ev = await api.injectEvent(body);
    msg.className = 'small msg-ok';
    msg.textContent = `Injected ${ev.id} (${ev.label}) on ${ev.shields.join(', ')} at ${fmtT(ev.onset_t)}.`;
    await fetchState(false);
  } catch (e) {
    fail1(`Inject failed: ${e.message}`);
  } finally {
    $('btn-inject').disabled = !S.state;
  }
}

// ---------- alert investigation drawer ----------
function openDrawer(id) {
  S.drawerId = id;
  S.detail = null;
  S.detailJson = '';
  S.reveal = false;
  $('drawer').classList.add('open');
  $('drawer-bg').classList.add('open');
  $('drawer').setAttribute('aria-hidden', 'false');
  $('drawer-title').textContent = `Alert ${id}`;
  $('drawer-body').innerHTML = '<p class="muted">Loading alert…</p>';
  clearInterval(S.drawerTimer);
  S.drawerTimer = setInterval(() => { if (S.running && S.drawerId) loadDetail(S.drawerId); }, 2000);
  loadDetail(id);
  $('drawer-close').focus();
}

function closeDrawer() {
  if (!S.drawerId) return;
  disposeCharts($('drawer-body'));
  S.drawerId = null;
  S.detail = null;
  S.detailJson = '';
  clearInterval(S.drawerTimer);
  S.drawerTimer = null;
  $('drawer').classList.remove('open');
  $('drawer-bg').classList.remove('open');
  $('drawer').setAttribute('aria-hidden', 'true');
}

async function loadDetail(id) {
  try {
    const d = await api.getAlert(id);
    if (S.drawerId !== id) return;
    const json = JSON.stringify(d);
    if (json === S.detailJson) return; // unchanged: keep the DOM (and focus) as it is
    S.detail = d;
    S.detailJson = json;
    renderDrawer(d);
  } catch (e) {
    if (S.drawerId !== id) return;
    disposeCharts($('drawer-body'));
    $('drawer-body').innerHTML = `<p class="msg-err">Could not load alert ${esc(id)}: ${esc(e.message)}</p>`;
  }
}

// Rule evidence value: fractions as percentages, scores with 2 decimals, everything else 1 decimal.
const evVal = (v, unit) => (unit === 'fraction' ? pct(v) : fmtNum(v, unit === 'score' ? 2 : 1));

const gtText = (ev) => (ev
  ? `<p>Matched injected event <span class="num">${esc(ev.id)}</span>: ${esc(ev.label)} on ${esc(ev.shields.join(', '))}, onset ${fmtT(ev.onset_t)}, ends ${fmtT(ev.end_t)}.</p>`
  : '<p>No matching injected event (possible false alarm).</p>');

function renderDrawer(d) {
  const body = $('drawer-body');
  disposeCharts(body);
  const chans = Object.keys(d.series.channels);
  const shieldsAi = Object.keys(d.series.ai_score);
  const fch = Object.keys(d.features);
  const table = (head, rows) => `<div class="scroll"><table class="tbl"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  body.innerHTML = `
    <section>
      <div class="row">
        <span class="pill cat-${esc(d.category)}">${esc(d.category)}</span>
        <span class="pill sev-${esc(d.severity)}">severity ${esc(d.severity)}</span>
        <span class="pill">${d.active ? 'active' : 'closed'}</span>
      </div>
      <h3 style="margin-top:8px; font-size:14px">${esc(d.id)} · ${esc(d.title)}</h3>
      <div class="grid2 small">
        <div>Shields: <span class="num">${esc(d.shields.join(', '))}</span></div>
        <div>Opened: <span class="num">${fmtT(d.opened_t)}</span></div>
        <div>Last update: <span class="num">${fmtT(d.last_t)}</span></div>
        <div title="Prioritisation score 0–100, not a probability">Priority <b class="num">${d.priority}</b> / 100</div>
      </div>
      <p class="hint">Prioritisation score, not a hazard probability.</p>
    </section>
    <section><h3>Explanation</h3><p>${esc(d.explanation)}</p></section>
    ${researchCard(d.research)}
    <section>
      <h3>Time-series evidence <span class="hint">shaded: alert window ${fmtT(d.opened_t)} to ${fmtT(d.last_t)}</span></h3>
      <div id="d-chart-ch"></div>
      <div id="d-chart-ai" style="margin-top:8px"></div>
    </section>
    <section>
      <h3>Rules that fired</h3>
      ${d.evidence.length ? table('<th>Rule</th><th>Channel</th><th class="n">Time</th><th class="n">Observed vs threshold</th><th>Description</th>',
        d.evidence.map((e) => `<tr><td class="num">${esc(e.rule)}</td><td class="num">${esc(e.channel)}</td><td class="n">${fmtT(e.t)}</td>
          <td class="n">${evVal(e.observed, e.unit)} <span class="muted">vs ${evVal(e.threshold, e.unit)}${e.unit === 'fraction' ? '' : ` ${esc(e.unit)}`}</span></td><td>${esc(e.description)}</td></tr>`).join(''))
        : '<p class="empty">No rules recorded.</p>'}
    </section>
    <section>
      <h3>AI anomaly score <span class="hint">1.0 = calibrated alert threshold</span></h3>
      <div class="grid2">
        ${kv('Score max', fmtNum(d.ai_detail.score_max, 2), 'Highest normalised Isolation Forest score during the alert')}
        ${kv('At time', fmtT(d.ai_detail.t_max), 'time of the highest score (t_max)')}
      </div>
      <p class="hint">Isolation Forest trained on normal-only synthetic data. Threshold ${fmtNum(d.ai_detail.threshold, 1)}.</p>
    </section>
    <section>
      <h3>Feature values</h3>
      ${fch.length ? table(`<th>Feature</th>${fch.map((c) => `<th class="n">${esc(c)}</th>`).join('')}`,
        FEATURES.map(([key, label, mult]) => `<tr><td>${esc(label)}</td>${fch.map((c) => {
          const f = d.features[c], v = f ? f[key] : null;
          return `<td class="n">${v == null ? '—' : fmtNum(v * mult, mult === 100 ? 1 : 2)}</td>`;
        }).join('')}</tr>`).join(''))
        : '<p class="empty">No features.</p>'}
    </section>
    <section>
      <h3>Data quality</h3>
      <p><span class="pill is-${esc(d.data_quality.status)}">${esc(d.data_quality.status)}</span> ${esc(d.data_quality.note)}</p>
    </section>
    <section>
      <h3>Neighbouring shields</h3>
      ${d.neighbors.length ? table('<th>Shield</th><th class="n">Mean</th><th class="n">Deviation</th><th>Status</th>',
        d.neighbors.map((n) => `<tr><td class="num">${esc(n.shield)}</td><td class="n">${n.mean_bar == null ? '—' : `${fmtNum(n.mean_bar, 1)} bar`}</td>
          <td class="n">${n.deviation_bar == null ? '—' : `${n.deviation_bar > 0 ? '+' : ''}${fmtNum(n.deviation_bar, 1)} bar`}</td>
          <td><span class="pill is-${esc(n.status)}">${esc(n.status)}</span></td></tr>`).join(''))
        : '<p class="empty">No neighbouring shields.</p>'}
    </section>
    <section>
      <h3>Recommended verification steps</h3>
      <ol class="steps">${d.verification_steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ol>
    </section>
    <section><h3>Uncertainty</h3><p class="callout">${esc(d.uncertainty)}</p></section>
    <section>
      <h3>Priority formula</h3>
      <div class="formula">${esc(d.priority_formula)}</div>
    </section>
    <section>
      <h3>Synthetic ground truth
        <button id="btn-reveal" class="small">${S.reveal ? 'Hide ground truth' : 'Reveal ground truth'}</button>
      </h3>
      ${S.reveal ? gtText(d.matched_event) : '<p class="hint">Hidden so the alert can be judged blind.</p>'}
    </section>`;

  lineChart($('d-chart-ch'), {
    t: d.series.t,
    series: chans.map((c, k) => ({ name: c, values: d.series.channels[c], color: LEG_COLORS[k % LEG_COLORS.length], unit: 'bar' })),
    yLabel: 'bar', unit: 'bar', height: 260,
    bands: [{ t0: d.opened_t, t1: d.last_t, color: 'var(--alert)', label: 'alert' }],
    title: `${d.id} channels`,
  });
  lineChart($('d-chart-ai'), {
    t: d.series.t,
    series: shieldsAi.map((s, k) => ({ name: s, values: d.series.ai_score[s], color: LEG_COLORS[k % LEG_COLORS.length], unit: '' })),
    yLabel: 'score', yMin: 0, height: 120,
    bands: [{ t0: d.opened_t, t1: d.last_t, color: 'var(--alert)', label: '' }],
    hLines: [{ y: 1.0, label: 'Alert threshold (1.0)', color: 'var(--alert)', dash: '4 3' }],
    title: `${d.id} AI score`,
  });
}

function researchCard(r) {
  if (!r || (!r.isolation && !r.change_point && !r.leak)) return '';
  const iso = r.isolation, cp = r.change_point, lk = r.leak;
  const parts = [];
  if (iso) {
    const sc = Object.entries(iso.scores || {});
    const top = sc.length ? Math.max(...sc.map(([, v]) => v), 1e-9) : 1;
    parts.push(`<div><div class="row"><span class="pill hyp">${esc(HYP_LABEL[iso.hypothesis] || iso.hypothesis)}</span>
      <span class="pill cat-${esc(iso.category)}">${esc(iso.category)}</span>
      <span class="small muted">match ${fmtNum(iso.match, 2)} · margin ${fmtNum(iso.margin, 2)} over ${esc(HYP_LABEL[iso.runner_up] || iso.runner_up)} · ${fmtNum(iso.evidence_samples, 0)} samples of evidence</span></div>
      <p class="small" style="margin:6px 0 0">${esc(iso.text)}</p>
      <div class="hyp-bars">${sc.map(([h, v], k) => `<span class="${k === 0 ? 'best' : ''}">${esc(HYP_LABEL[h] || h)}</span>
        <span class="meter"><i style="width:${Math.max(2, (v / top) * 100)}%;--c:${k === 0 ? 'var(--accent)' : 'var(--border-2)'}"></i></span><span class="num small">${fmtNum(v, 2)}</span>`).join('')}</div>
      <div class="resid">${Object.entries(iso.residuals || {}).map(([k, v]) => `<span class="${v ? 'on' : ''}" title="${esc(RESID_LABEL[k] || k)}">${esc(k)}</span>`).join('')}</div></div>`);
  }
  const cells = [];
  if (cp) {
    cells.push(kv('Change point', fmtT(cp.onset_t), `${cp.channel}, estimated onset (last zero of the CUSUM)`));
    cells.push(kv('Shift', `${cp.shift_bar > 0 ? '+' : ''}${fmtNum(cp.shift_bar, 1)} bar`, `${cp.direction} vs physics-model prediction`));
    cells.push(kv('Statistic', `${fmtNum(cp.statistic, 1)} / h ${fmtNum(cp.threshold, 1)}`, 'CUSUM statistic vs threshold'));
    cells.push(kv('p-value', fmtP(cp.p_value), cp.fdr_reject ? 'rejected by BH (face-wide FDR)' : 'not rejected by BH'));
  }
  if (lk) cells.push(kv('Leak coefficient', `${fmtNum(lk.k_per_s * 1e4, 2)}·10⁻⁴/s`, `${lk.channel}, z = ${fmtNum(lk.z, 1)}`));
  return `<section class="research-card"><h3>Research analysis <span class="hint">Kalman–CUSUM, conformal FDR, parity-space fault isolation</span></h3>
    ${parts.join('')}${cells.length ? `<div class="grid2" style="margin-top:10px">${cells.join('')}</div>` : ''}</section>`;
}

// ---------- research tab ----------
async function maybeRefreshResearch(force = false) {
  const R = S.research;
  if (R.busy) return;
  const t = S.state ? S.state.sim.t : 0;
  if (!force && R.lastT >= 0 && t - R.lastT < 120 && R.info) return;   // every 2 sim-minutes
  R.busy = true;
  try {
    const [info, cycles, roof] = await Promise.all([
      R.info && !force ? Promise.resolve(R.info) : api.getResearchInfo(), api.getCycles(), api.getRoofMap()]);
    R.info = info; R.cycles = cycles; R.roof = roof; R.lastT = t;
    if (FACE) FACE.forecast = roof && roof.available && roof.weighting ? roof.weighting : null;
    renderResearch();
  } catch (e) {
    $('roof-note').textContent = `Could not load research analytics: ${e.message}`;
  } finally {
    R.busy = false;
  }
}

function renderResearch() {
  const { info, cycles, roof } = S.research;
  // roof map
  if (roof && roof.available) {
    const flat = roof.mean_bar.flat().filter((v) => v != null);
    const lo = Math.floor(Math.min(...flat) / 5) * 5, hi = Math.ceil(Math.max(...flat) / 5) * 5;
    const sc = { min: lo, max: Math.max(hi, lo + 10), stops: [[0, '#10161F'], [0.35, '#1E4E5C'], [0.6, '#2E9C8F'], [0.82, '#E3B341'], [1, '#E5484D']] };
    const w = roof.weighting || {};
    const marks = [];
    const peaks = (w.peaks_m || []).map((p) => (typeof p === 'number' ? p : p.retreat_m)).filter((m) => m != null);
    peaks.forEach((m) => marks.push({ row: m, label: `peak ${fmtNum(m, 1)} m`, color: 'rgba(230,237,243,0.6)', dash: '2 3' }));
    if (w.next_m != null) marks.push({ row: Math.min(w.next_m, roof.retreat_m[roof.retreat_m.length - 1]), label: `forecast ${fmtNum(w.next_m, 1)} m`, color: '#E3B341' });
    heatmap($('chart-roof'), {
      rows: roof.retreat_m, cols: roof.shields, values: roof.mean_bar, colorScale: sc, selected: S.selected, onColClick: selectShield,
      height: 360, legendLabel: 'Kriged TWAP (bar)', rowFormat: (m) => `${fmtNum(m, 1)} m`, valueLabel: 'Kriged TWAP',
      extra: (k, j) => `<div class="tip-row"><span>Posterior sd</span><b>${fmtNum(roof.sd_bar[k][j], 1)} bar</b></div>`,
      marks, title: 'Roof-load map',
    });
    const bands = peaks.map((m) => ({ t0: m - 0.25, t1: m + 0.25, color: 'var(--text-2)', label: '' }));
    if (w.next_m != null && w.next_sd_m != null) bands.push({ t0: w.next_m - w.next_sd_m, t1: w.next_m + w.next_sd_m, color: '#E3B341', label: 'forecast' });
    lineChart($('chart-profile'), {
      t: roof.retreat_m, series: [{ name: 'Face-average TWAP', values: roof.face_profile_bar, color: '#E3B341', unit: 'bar' }],
      xFormat: (m) => `${fmtNum(m, 1)} m`, yLabel: 'bar', height: 260, bands, title: 'Face profile along the retreat',
    });
    $('roof-kpis').innerHTML = [
      kpi('Cycles mapped', roof.n_cycles),
      kpi('Weighting interval', w.interval_m != null ? fmtNum(w.interval_m, 1) : '—', 'm', '', 'Mean distance between detected weighting peaks'),
      kpi('Periodogram', w.period_m != null ? fmtNum(w.period_m, 1) : '—', 'm', '', 'Least-squares periodogram peak'),
      kpi('Next weighting', w.next_m != null ? `${fmtNum(w.next_m, 1)} ± ${fmtNum(w.next_sd_m, 1)}` : '—', 'm', 'warn', 'Forecast retreat position of the next periodic weighting'),
    ].join('');
    $('roof-note').textContent = `Status: ${w.status || '—'}. Kernel: ${roof.kernel.type}, length ${roof.kernel.length_retreat_m} m × ${roof.kernel.length_shields} shields, signal sd ${roof.kernel.signal_sd_bar} bar, noise sd ${roof.kernel.noise_sd_bar} bar.`;
  } else {
    $('chart-roof').innerHTML = `<p class="empty">${esc((roof && roof.message) || 'Run the simulation to accumulate completed cycles (about 10 sim-minutes per cycle). Use speed 60× or 120×.')}</p>`;
    $('chart-profile').innerHTML = '';
    $('roof-kpis').innerHTML = kpi('Cycles mapped', roof ? roof.n_cycles ?? 0 : 0);
    $('roof-note').textContent = '';
  }
  // cycles
  if (cycles && cycles.available && cycles.n_cycles) {
    const lt = cycles.loading_types || {};
    const fp = cycles.fpca;
    $('cyc-kpis').innerHTML = [
      kpi('Cycles', cycles.n_cycles), kpi('Outliers', cycles.n_outliers, '', cycles.n_outliers ? 'warn' : 'good'),
      ...Object.entries(lt).map(([k, v]) => kpi(k, v)),
      kpi('FPCA var. (3 PCs)', fp && fp.explained ? pctS(fp.explained.reduce((a, b) => a + b, 0)) : '—'),
    ].join('');
    const curves = cycles.recent_curves || [];
    const n = curves.length ? curves[0].curve.length : 64;
    const t = Array.from({ length: n }, (_, k) => (k / (n - 1)) * 100);
    const series = curves.map((c) => ({ name: `${c.shield} #${c.index}`, values: c.curve, color: c.outlier ? '#E5484D' : '#4C9AFF', unit: 'bar', thin: !c.outlier }));
    if (fp && fp.mean) series.push({ name: 'FPCA mean', values: fp.mean, color: '#E3B341', unit: 'bar' });
    lineChart($('chart-curves'), { t, series, xFormat: (v) => `${Math.round(v)}%`, yLabel: 'bar', height: 230, title: 'Recent cycle curves' });
    if (fp && fp.components) {
      lineChart($('chart-fpca'), {
        t, series: fp.components.map((c, k) => ({ name: `PC${k + 1} (${pctS(fp.explained[k])})`, values: c, color: LEG_COLORS[k], unit: '' })),
        xFormat: (v) => `${Math.round(v)}%`, yLabel: 'loading', height: 170, decimals: 3, title: 'Functional principal components',
      });
    } else $('chart-fpca').innerHTML = '<p class="hint">Principal components appear after the library holds enough cycles.</p>';
    $('cyc-table').innerHTML = `<table class="tbl"><thead><tr><th>Shield</th><th class="n">Retreat</th><th class="n">P set</th><th class="n">P final</th><th class="n">TWAP</th><th>Loading</th><th class="n">T²</th><th class="n">SPE</th><th>FPCA</th></tr></thead><tbody>
      ${(cycles.recent || []).map((c) => `<tr class="${c.outlier ? 'hl' : ''}"><td class="num">${esc(c.shield)} #${c.index}</td><td class="n">${fmtNum(c.retreat_m, 1)} m</td>
        <td class="n">${fmtNum(c.p_set_bar, 0)}</td><td class="n">${fmtNum(c.p_final_bar, 0)}</td><td class="n">${fmtNum(c.twap_bar, 0)}</td><td>${esc(c.loading_type || '—')}</td>
        <td class="n">${fmtNum(c.t2, 1)}</td><td class="n">${fmtNum(c.spe, 0)}</td><td>${c.outlier ? `<span class="pill sev-high">${esc(c.outlier_reason || 'outlier')}</span>` : '<span class="muted">—</span>'}</td></tr>`).join('')}
      </tbody></table>`;
  } else {
    $('cyc-kpis').innerHTML = '';
    $('chart-curves').innerHTML = '<p class="empty">No completed cycles yet. Each support completes one cycle every 10 sim-minutes.</p>';
    $('chart-fpca').innerHTML = '';
    $('cyc-table').innerHTML = '<p class="empty">No cycles yet.</p>';
  }
  // ARL design + calibration
  if (info) {
    const c = info.arl_curve;
    const lg = (v) => (v > 0 ? Math.log10(v) : null);
    lineChart($('chart-arl'), {
      t: c.map((r) => r.h),
      series: [
        { name: 'ARL₀ (samples between false alarms)', values: c.map((r) => lg(r.arl0_samples)), color: '#3FB27F' },
        { name: 'ARL₁, shift 1σ', values: c.map((r) => lg(r.arl1_delta1)), color: '#E3B341' },
        { name: 'ARL₁, shift 2σ', values: c.map((r) => lg(r.arl1_delta2)), color: '#F0883E' },
      ],
      xFormat: (v) => `h=${fmtNum(v, 0)}`, yFormat: (v) => `1e${fmtNum(v, 0)}`, valueFormat: (v) => fmtSci(10 ** v), yMin: 0, height: 240,
      bands: [{ t0: info.h_used - 0.15, t1: info.h_used + 0.15, color: '#E5484D', label: `h used ${fmtNum(info.h_used, 1)}` }],
      title: 'CUSUM run-length design',
    });
    const cal = info.calibration || {}, f = info.fdr || {};
    const row = (k, v, n = '') => `<tr><td>${esc(k)}</td><td class="n">${v}</td><td class="muted small">${esc(n)}</td></tr>`;
    $('calib-table').innerHTML = `<table class="tbl" style="margin-top:8px"><tbody>
      ${row('Reference value κ', fmtNum(info.cusum_k, 2), 'detects shifts of about 2κ innovation sd')}
      ${row('h (Siegmund theory)', fmtNum(cal.h_theory, 2), 'assumes i.i.d. N(0,1) innovations')}
      ${row('h (empirical, used)', fmtNum(cal.h_used, 2), `meets ${cal.target_false_alarms_per_h ?? '—'} face-wide false alarms/h on normal data`)}
      ${row('Up-crossings/h at h used', fmtNum(cal.upcrossings_per_h_at_h_used, 3), `${fmtNum(cal.hours, 0)} h of calibration data, seeds ${(cal.seeds || []).join(', ')}`)}
      ${row('Up-crossings/h at h theory', fmtNum(cal.upcrossings_per_h_at_h_theory, 3), 'why the theory value is not used: innovations are not i.i.d.')}
      ${row('Conformal calibration size', f.n_calibration ?? '—', `tail beyond ${fmtNum(f.tail_threshold, 1)}: exponential rate ${fmtNum(f.tail_rate, 3)}`)}
      ${row('FDR level α', f.alpha ?? '—', 'Benjamini–Hochberg across all channels at each sample')}
    </tbody></table>`;
    // signature matrix
    const F = info.fdi;
    if (F) {
      const sym = (v) => (v === 1 ? '<span class="req">●</span>' : v === 0 ? '<span class="abs">○</span>' : '<span class="dc">·</span>');
      $('sig-table').innerHTML = `<table class="tbl sig"><thead><tr><th>Hypothesis</th>${F.residuals.map((r) => `<th title="${esc(RESID_LABEL[r] || r)}">${esc(r)}</th>`).join('')}</tr></thead>
        <tbody>${Object.entries(F.signatures).map(([h, row2]) => `<tr><td title="${esc(F.text[h])}">${esc(HYP_LABEL[h] || h)}</td>${row2.map((v) => `<td>${sym(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>
        <p class="hint">Evidence for each hypothesis accumulates with exponential forgetting; required symptoms count double. Hover a row for its meaning.</p>`;
    }
  }
}
const pctS = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
function fmtSci(v) {
  if (v == null || !Number.isFinite(v)) return '—';
  if (v < 1e4) return fmtNum(v, v < 10 ? 1 : 0);
  const e = Math.floor(Math.log10(v));
  return `${(v / 10 ** e).toFixed(1)}e${e}`;
}

function showResearch() {
  maybeRefreshResearch(true);
}

// ---------- evaluation tab ----------
function showView(v) {
  S.view = v;
  document.querySelectorAll('.tab').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === v)));
  document.querySelectorAll('.view').forEach((s) => { s.hidden = s.dataset.view !== v; });
  if (v === 'eval' && !S.evalLoaded) loadEval();
  if (v === 'research') showResearch();
  if (v === 'live' && S.state) render();
}

async function loadEval() {
  S.evalLoaded = true;
  try {
    S.evalData = await api.getEvaluation();
    S.evalError = null;
  } catch (e) {
    S.evalError = `Could not load evaluation: ${e.message}`;
  }
  renderEval();
}

async function runEval() {
  if (S.evalBusy) return;
  S.evalBusy = true;
  S.evalError = null;
  renderEval();
  const before = S.evalData && S.evalData.generated_at;
  try {
    S.evalData = await api.runEvaluation();
  } catch (e) {
    // Behind a hosting proxy (e.g. Hugging Face Spaces) a request lasting several minutes can be cut
    // off while the server keeps running the evaluation; 409 means a run is already in progress.
    // In both cases wait for new results to appear instead of failing.
    if (e.status === 409 || e.status === undefined || (e.status >= 500 && e.status !== 501)) {
      S.evalError = null;
      const fresh = await waitForNewResults(before);
      if (fresh) S.evalData = fresh;
      else S.evalError = 'The evaluation did not report back within 30 minutes. Reload the page later to see new results.';
    } else {
      S.evalError = `Evaluation failed: ${e.message}`;
    }
  } finally {
    S.evalBusy = false;
    renderEval();
  }
}

async function waitForNewResults(before) {
  const t0 = Date.now();
  while (Date.now() - t0 < 30 * 60 * 1000) {
    await new Promise((r) => setTimeout(r, 15000));
    try {
      const d = await api.getEvaluation();
      if (d && d.available && d.generated_at !== before) return d;
    } catch (e) { /* server busy or restarting: keep waiting */ }
  }
  return null;
}

function renderEval() {
  const body = $('eval-body'), btn = $('btn-eval-run'), setup = $('eval-setup');
  if (api.backendMode() === 'wasm') {
    btn.hidden = true;
    if (!$('eval-wasm-note')) {
      const n = document.createElement('p');
      n.id = 'eval-wasm-note';
      n.className = 'hint';
      n.textContent = 'Saved results of the full run (python -m mineshield.evaluation). Re-running needs the Python server; in this in-browser version it would take far too long.';
      setup.after(n);
    }
  }
  disposeCharts(body);
  const d = S.evalData;
  const notes = [];
  if (S.evalBusy) notes.push('<p class="msg-ok">Running… the full suite (including simulator-shift and face-scaling studies) takes several minutes.</p>');
  if (S.evalError) notes.push(`<p class="msg-err">${esc(S.evalError)}</p>`);
  btn.disabled = S.evalBusy;
  if (!d) {
    btn.textContent = 'Run evaluation';
    setup.textContent = '';
    body.innerHTML = notes.join('') || '<p class="empty">Loading evaluation…</p>';
    return;
  }
  btn.textContent = S.evalBusy ? 'Running…' : d.available ? 'Re-run evaluation' : 'Run evaluation';
  if (!d.available) {
    setup.textContent = '';
    body.innerHTML = `${notes.join('')}<section class="panel"><h2>No evaluation results yet</h2>
      <p>${esc(d.message || 'Run the evaluation to produce results.')}</p>
      <p class="hint">The full suite takes several minutes; results are cached in data/eval_results.json.</p></section>`;
    return;
  }
  const su = d.setup, M = d.methods, cc = d.category_confusion;
  setup.textContent = `${su.episodes} episodes × ${su.episode_duration_s / 60} min · ${su.events_total} injected events · test seeds ${su.test_seeds.join(', ')} · generated ${d.generated_at}`;
  const bestOf = (key, pick) => {
    const vals = M.map((m) => m[key]).filter((v) => v != null);
    return vals.length ? pick(...vals) : null;
  };
  const best = {
    precision: bestOf('precision', Math.max), recall: bestOf('recall', Math.max), f1: bestOf('f1', Math.max),
    fp_per_hour: bestOf('fp_per_hour', Math.min), median_delay_s: bestOf('median_delay_s', Math.min),
    tp_events: bestOf('tp_events', Math.max), fn_events: bestOf('fn_events', Math.min),
    runtime_ms_per_step: bestOf('runtime_ms_per_step', Math.min),
  };
  const cls = (m, key) => (best[key] != null && m[key] === best[key] ? 'n best' : 'n');
  const short = (label) => label.replace(/\s*\(.*\)/, '');
  const methodRows = M.map((m) => `<tr>
    <td title="${esc(m.description)}">${m.id === 'mineshield_plus' || m.id === 'kalman_cusum' ? '<span class="pill hyp" style="margin-right:6px">new</span>' : ''}${esc(m.label)}</td>
    <td class="${cls(m, 'precision')}">${pct(m.precision)}</td>
    <td class="${cls(m, 'recall')}">${pct(m.recall)}</td>
    <td class="${cls(m, 'f1')}">${pct(m.f1)}</td>
    <td class="${cls(m, 'fp_per_hour')}">${fmtNum(m.fp_per_hour, 2)}</td>
    <td class="${cls(m, 'median_delay_s')}">${fmtNum(m.median_delay_s, 0)}</td>
    <td class="${cls(m, 'tp_events')}">${m.tp_events}</td>
    <td class="${cls(m, 'fn_events')}">${m.fn_events}</td>
    <td class="n">${m.alerts_total}</td>
    <td class="${cls(m, 'runtime_ms_per_step')}">${fmtNum(m.runtime_ms_per_step, 1)}</td>
  </tr>`).join('');
  const types = S.config ? S.config.event_types : [];
  const scenRows = types.map((t) => `<tr><td>${esc(t.label)}</td>${M.map((m) => {
    const c = d.by_scenario && d.by_scenario[m.id] ? d.by_scenario[m.id][t.type] : null;
    if (!c) return '<td class="n">—</td>';
    const bg = `color-mix(in srgb, var(--ok) ${Math.round(c.recall * 40)}%, transparent)`;
    return `<td class="n cell-recall" style="background:${bg}">${c.detected}/${c.events} (${Math.round(c.recall * 100)}%)
      <div class="muted small">median ${c.median_delay_s == null ? '—' : `${fmtNum(c.median_delay_s, 0)} s`}</div></td>`;
  }).join('')}</tr>`).join('');
  const ccP = d.category_confusion_by_method && d.category_confusion_by_method.mineshield_plus ? d.category_confusion_by_method.mineshield_plus : cc;
  const confRows = ccP.labels.map((lab, r) => `<tr><th style="text-align:left;font-weight:500">${esc(lab)}</th>${ccP.matrix[r]
    .map((v, c) => `<td class="n${r === c ? ' diag' : ''}">${v}</td>`).join('')}</tr>`).join('');
  const diffRows = (d.difficult_cases || []).map((c) => `<tr><td>${esc(c.name)}</td><td>${esc(c.description)}</td>${M
    .map((m) => `<td>${esc((c.results && c.results[m.id]) ?? '—')}</td>`).join('')}</tr>`).join('');
  const byId = Object.fromEntries(M.map((m) => [m.id, m]));
  const plus = byId.mineshield_plus, hyb = byId.mineshield_hybrid;
  const headline = plus && hyb ? `<div class="headline">
      <div class="h"><div class="k">F1 · MineShield+</div><div class="v">${pct(plus.f1)}</div><div class="d">hybrid ${pct(hyb.f1)} · fixed threshold ${pct(byId.fixed_threshold ? byId.fixed_threshold.f1 : null)}</div></div>
      <div class="h"><div class="k">False alerts per hour</div><div class="v">${fmtNum(plus.fp_per_hour, 2)}</div><div class="d">hybrid ${fmtNum(hyb.fp_per_hour, 2)}</div></div>
      <div class="h"><div class="k">Recall</div><div class="v">${pct(plus.recall)}</div><div class="d">${plus.tp_events}/${plus.tp_events + plus.fn_events} injected events</div></div>
      ${d.isolation ? `<div class="h"><div class="k">Fault isolation accuracy</div><div class="v">${pct(d.isolation.accuracy)}</div><div class="d">${d.isolation.correct}/${d.isolation.total} detected events</div></div>` : ''}
      ${delayGain(d)}
    </div>` : '';
  const shiftT = shiftTable(d, M, short), scaleT = scalingTable(d, M, short), isoT = isolationTable(d);
  body.innerHTML = `${notes.join('')}${headline}
    <div class="eval-grid">
      <section class="panel wide"><h2>Matching rule</h2>
        <p class="doc-p">${esc(su.matching_rule)}</p>
        <p class="hint">Train seeds ${su.train_seeds.join(', ')} · validation seeds ${su.validation_seeds.join(', ')} · test seeds ${su.test_seeds.join(', ')}.</p>
      </section>
      <section class="panel wide"><h2>Methods</h2>
        <div class="scroll"><table class="tbl"><thead><tr>
          <th>Method</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">False alerts / h</th>
          <th class="n">Median delay (s)</th><th class="n">TP events</th><th class="n">Missed events</th><th class="n">Alerts</th><th class="n">Runtime (ms/step)</th>
        </tr></thead><tbody>${methodRows}</tbody></table></div>
        <p class="hint">Green marks the best value in each column. Precision, recall and F1 are shown as percentages.</p>
      </section>
      <section class="panel"><h2>Precision, recall and F1</h2><div id="eval-bars"></div></section>
      <section class="panel"><h2>Category confusion (${esc((d.category_confusion_by_method && d.category_confusion_by_method.mineshield_plus ? d.category_confusion_by_method.mineshield_plus : cc).method)})</h2>
        <div class="scroll"><table class="tbl matrix"><thead><tr><th>Truth ↓ · predicted →</th>${ccP.columns.map((c) => `<th class="n">${esc(c)}</th>`).join('')}</tr></thead>
        <tbody>${confRows}</tbody></table></div>
        <p class="hint">Rows are the true category. The last column counts events that were missed.</p>
      </section>
      <section class="panel wide"><h2>Recall by scenario type</h2>
        <div class="scroll"><table class="tbl"><thead><tr><th>Scenario</th>${M.map((m) => `<th class="n">${esc(short(m.label))}</th>`).join('')}</tr></thead>
        <tbody>${scenRows}</tbody></table></div>
        <p class="hint">Cell: detected / injected events (recall), with median delay to the first matching alert. Shading scales with recall.</p>
      </section>
      ${shiftT}
      ${scaleT}
      ${isoT}
      <section class="panel wide"><h2>Difficult cases</h2>
        <div class="scroll"><table class="tbl"><thead><tr><th>Case</th><th>Description</th>${M.map((m) => `<th>${esc(short(m.label))}</th>`).join('')}</tr></thead>
        <tbody>${diffRows}</tbody></table></div>
      </section>
      <section class="panel wide"><h2>Limitations</h2>
        <ul>${(d.limitations || []).map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
      </section>
    </div>`;
  barChart($('eval-bars'), {
    categories: M.map((m) => ({ fixed_threshold: 'Fixed', rolling_mad: 'MAD', isolation_forest: 'IForest', mineshield_hybrid: 'Hybrid',
      kalman_cusum: 'KF-CUSUM', mineshield_plus: 'MineShield+' }[m.id] || short(m.label))),
    groups: [
      { name: 'Precision', values: M.map((m) => m.precision), color: '#4C9AFF' },
      { name: 'Recall', values: M.map((m) => m.recall), color: '#3FB27F' },
      { name: 'F1', values: M.map((m) => m.f1), color: '#E3B341' },
    ],
    yMax: 1, yLabel: 'score', valueFormat: (v) => `${Math.round(v * 100)}%`, height: 280,
  });
}

function delayGain(d) {
  const bs = d.by_scenario;
  if (!bs || !bs.mineshield_plus || !bs.mineshield_hybrid) return '';
  const a = bs.mineshield_plus.gradual_rise, b = bs.mineshield_hybrid.gradual_rise;
  if (!a || !b || a.median_delay_s == null || b.median_delay_s == null) return '';
  return `<div class="h"><div class="k">Gradual-rise detection delay</div><div class="v">${fmtNum(a.median_delay_s, 0)} s</div>
    <div class="d">hybrid ${fmtNum(b.median_delay_s, 0)} s · <b>${fmtNum(b.median_delay_s / Math.max(a.median_delay_s, 1), 1)}× faster</b></div></div>`;
}

function shiftTable(d, M, short) {
  if (!d.shift || !d.shift.length) return '';
  const rows = d.shift.map((v) => {
    const best = Math.max(...M.map((m) => (v.methods[m.id] ? v.methods[m.id].f1 ?? -1 : -1)));
    const idt = v.identified ? `<div class="muted small">identified τ_load ${fmtNum(v.identified.tau_load_s, 1)} s, noise ${fmtNum(v.identified.noise_bar, 2)} bar, h ${fmtNum(v.identified.h_used, 1)}</div>` : '';
    return `<tr class="${v.recalibrated ? 'sub' : ''}"><td title="${esc(v.description)}">${v.recalibrated ? '↳ ' : ''}${esc(v.name)}${idt}</td>${M.map((m) => {
      const r = v.methods[m.id];
      if (!r) return '<td class="n">—</td>';
      return `<td class="n${r.f1 === best ? ' best' : ''}">${fmtNum(r.f1, 2)}<div class="muted small">${fmtNum(r.fp_per_hour, 1)} FA/h</div></td>`;
    }).join('')}</tr>`;
  }).join('');
  return `<section class="panel wide"><h2>Robustness under simulator shift</h2>
    <p class="sub">The simulator departs from what the detectors were designed and calibrated for. Cell: F1, with false alerts per hour below. ↳ rows: the digital twin is first re-identified from one hour of the site's own normal telemetry (setting-curve time constant and sensor noise by profile least squares), and the CUSUM threshold is re-calibrated on the recalibrated twin.</p>
    <div class="scroll"><table class="tbl"><thead><tr><th>Variant</th>${M.map((m) => `<th class="n">${esc(short(m.label))}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div>
    <p class="hint">Hover a variant for its description. ${d.shift[0].episodes} episode(s) per variant.</p></section>`;
}

function scalingTable(d, M, short) {
  if (!d.scaling || !d.scaling.length) return '';
  const rows = d.scaling.map((r) => `<tr><td class="num">${r.n_shields} shields · ${r.channels} channels</td>${M.map((m) => `<td class="n">${fmtNum(r.false_alerts_per_hour[m.id], 1)}</td>`).join('')}</tr>`).join('');
  return `<section class="panel"><h2>False alerts against face length</h2>
    <p class="sub">Normal operation only; false alerts per hour as the number of monitored channels grows. The Kalman–CUSUM bank, with its threshold calibrated face-wide, stays at zero up to 96 shields. The remaining false alerts in the hybrid and MineShield+ come from the Isolation Forest path, whose threshold is per channel.</p>
    <div class="scroll"><table class="tbl"><thead><tr><th>Face</th>${M.map((m) => `<th class="n">${esc(short(m.label))}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div></section>`;
}

function isolationTable(d) {
  const I = d.isolation;
  if (!I || !I.by_type) return '';
  const types = S.config ? Object.fromEntries(S.config.event_types.map((t) => [t.type, t.label])) : {};
  return `<section class="panel"><h2>Fault isolation (MineShield+)</h2>
    <p class="sub">Share of detected events whose parity-space hypothesis is consistent with the injected fault.</p>
    <table class="tbl"><thead><tr><th>Scenario</th><th class="n">Correct</th><th class="n">Rate</th></tr></thead><tbody>
    ${Object.entries(I.by_type).map(([k, v]) => `<tr><td>${esc(types[k] || k)}</td><td class="n">${v.correct}/${v.total}</td><td class="n${v.correct === v.total ? ' best' : ''}">${v.total ? pct(v.correct / v.total) : '—'}</td></tr>`).join('')}
    </tbody></table></section>`;
}

// ---------- boot ----------
api.onProgress((text, isError) => {
  const box = $('boot');
  if (!text) { box.hidden = true; return; }
  box.hidden = false;
  $('boot-text').textContent = text;
  box.classList.toggle('err', !!isError);
});
wire();
initSim();
showView('live');
renderChips();
loadConfig();

function wire() {
  document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => showView(b.dataset.tab)));
  $('btn-run').addEventListener('click', () => (S.running ? pause() : start()));
  $('btn-step').addEventListener('click', step);
  $('btn-reset').addEventListener('click', doReset);
  $('err-retry').addEventListener('click', retry);
  $('face-color').addEventListener('change', (e) => {
    S.colorBy = e.target.value;
    renderLegend();
    if (S.state) renderFace();
  });
  $('show-gt').addEventListener('change', (e) => {
    S.showGT = e.target.checked;
    if (S.state) renderShield();
  });
  $('btn-research-refresh').addEventListener('click', () => maybeRefreshResearch(true));
  ['p-seed', 'p-shields', 'p-legs', 'p-noise', 'p-trend', 'p-weight'].forEach((id) => $(id).addEventListener('input', validateReset));
  $('ev-type').addEventListener('change', onTypeChange);
  $('ev-shield').addEventListener('change', updateScope);
  $('ev-leg').addEventListener('change', updateScope);
  $('btn-inject').addEventListener('click', doInject);
  $('alerts-list').addEventListener('click', (e) => {
    const b = e.target.closest('.alert-row');
    if (b) openDrawer(b.dataset.id);
  });
  $('drawer-body').addEventListener('click', (e) => {
    if (e.target.closest('#btn-reveal') && S.detail) {
      S.reveal = !S.reveal;
      renderDrawer(S.detail);
      $('btn-reveal').focus();
    }
  });
  $('drawer-close').addEventListener('click', closeDrawer);
  $('drawer-bg').addEventListener('click', closeDrawer);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && S.drawerId) closeDrawer(); });
  $('btn-eval-run').addEventListener('click', runEval);
}
