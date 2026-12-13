// The only module that talks to the backend.
//
// Two backends, same contract (docs/API_CONTRACT.md):
//  * 'http': the FastAPI server (python run.py) under /api;
//  * 'wasm': the same Python package running in the browser with Pyodide (pyworker.js), used on
//    static hosting where no server exists. Chosen by <meta name="mineshield-backend"> or, if that
//    is absent, by probing /api/config.
export const exportExperimentUrl = '/api/export/experiment.json';
export const exportTelemetryUrl = '/api/export/telemetry.csv';

let mode = null;          // 'http' | 'wasm'
let modePromise = null;
let worker = null;
let seq = 0;
const pending = new Map();
let progressCb = () => {};
let workerReady = false;

export const onProgress = (fn) => { progressCb = fn; };
export const backendMode = () => mode;

function detect() {
  if (modePromise) return modePromise;
  modePromise = (async () => {
    const meta = document.querySelector('meta[name="mineshield-backend"]');
    const want = meta ? meta.content : 'auto';
    if (want === 'http' || want === 'wasm') { mode = want; return mode; }
    try {
      const r = await fetch('/api/config', { cache: 'no-store' });
      const ct = r.headers.get('content-type') || '';
      mode = r.ok && ct.includes('json') ? 'http' : 'wasm';
    } catch (e) {
      mode = 'wasm';
    }
    return mode;
  })();
  return modePromise;
}

function startWorker() {
  if (worker) return;
  worker = new Worker(new URL('pyworker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === 'progress') { progressCb(m.text, false); return; }
    if (m.type === 'ready') { workerReady = true; progressCb(null, false); return; }
    if (m.type === 'fatal') {
      progressCb(`Could not start the in-browser backend: ${m.text}`, true);
      for (const [, p] of pending) p.reject(Object.assign(new Error(m.text), { status: 0 }));
      pending.clear();
      return;
    }
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    p.resolve(m);
  };
  worker.onerror = (e) => {
    progressCb(`Could not start the in-browser backend: ${e.message || 'worker error'}`, true);
  };
}

function wasmCall(method, path, body) {
  startWorker();
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, method, url: path, body });
  });
}

async function request(method, path, body, raw = false) {
  await detect();
  if (mode === 'wasm') {
    const res = await wasmCall(method, path, body);
    if (res.status !== 200) {
      const d = res.body && res.body.detail;
      const err = new Error(typeof d === 'string' ? d : `HTTP ${res.status}`);
      err.status = res.status || undefined;
      throw err;
    }
    return res.body;
  }
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (e) {
    throw new Error(`Backend not reachable (${method} ${path})`);
  }
  const text = await res.text();
  if (raw && res.ok) return text;
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch (e) {
    data = null;
  }
  if (!res.ok) {
    const d = data && data.detail;
    const msg = typeof d === 'string' ? d : d ? JSON.stringify(d) : `HTTP ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

const qs = (o) => new URLSearchParams(o).toString();

export const getConfig = () => request('GET', '/api/config');
export const resetSim = (body = {}) => request('POST', '/api/sim/reset', body);
export const stepSim = (body) => request('POST', '/api/sim/step', body);
export const getState = (shield, windowS = 300) => request('GET', '/api/state?' + qs({ shield, window_s: windowS }));
export const getAlert = (id) => request('GET', '/api/alerts/' + encodeURIComponent(id));
export const getEvaluation = () => request('GET', '/api/evaluation');
export const runEvaluation = () => request('POST', '/api/evaluation/run');
// Body: {type, shield, leg?, magnitude?, duration_s?} -> EventRecord (docs/API_CONTRACT.md).
export const injectEvent = (body) => request('POST', '/api/sim/inject', body);
export const getResearchInfo = () => request('GET', '/api/research/info');
export const getCycles = () => request('GET', '/api/research/cycles');
export const getRoofMap = () => request('GET', '/api/research/roofmap');
export const isWorkerReady = () => workerReady;

// In 'wasm' mode the export links cannot point at a URL; build the file in memory instead.
export async function download(kind) {
  const isCsv = kind === 'telemetry';
  const path = isCsv ? exportTelemetryUrl : exportExperimentUrl;
  const data = await request('GET', path, undefined, true);
  const text = isCsv ? data : JSON.stringify(data, null, 2);
  const blob = new Blob([text], { type: isCsv ? 'text/csv' : 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = isCsv ? 'mineshield_telemetry.csv' : 'mineshield_experiment.json';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
