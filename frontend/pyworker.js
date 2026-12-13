// Module web worker that runs the whole MineShield Python backend in the browser with Pyodide.
// Used when no server answers /api (e.g. a free static hosting such as a Hugging Face Static
// Space). Messages in: {id, method, url, body}. Messages out: {type:'progress', text} while
// booting, {type:'ready'}, {type:'fatal', text}, and {id, status, kind, body} per request.
const PYODIDE_VERSION = '314.0.8';
// Mirrors of the same files, tried in order: some networks (e.g. a few ISPs) cannot resolve
// cdn.jsdelivr.net while its Fastly / G-Core hosts work.
const PYODIDE_MIRRORS = ['cdn.jsdelivr.net', 'fastly.jsdelivr.net', 'gcore.jsdelivr.net']
  .map((h) => `https://${h}/pyodide/v${PYODIDE_VERSION}/full/`);
const IMPORT_TIMEOUT_MS = 20000;

async function importPyodide() {
  const errors = [];
  for (const base of PYODIDE_MIRRORS) {
    try {
      const mod = await Promise.race([
        import(`${base}pyodide.mjs`),
        new Promise((_, rej) => setTimeout(() => rej(new Error('timed out')), IMPORT_TIMEOUT_MS)),
      ]);
      return { loadPyodide: mod.loadPyodide, indexURL: base };
    } catch (e) {
      errors.push(`${new URL(base).host}: ${e && e.message ? e.message : e}`);
      progress(`Could not reach ${new URL(base).host}, trying a mirror…`);
    }
  }
  throw new Error(`could not download the Python runtime from any mirror (${errors.join('; ')}). Check the internet connection or firewall.`);
}
const APP_DIR = '/home/pyodide/app';

const progress = (text) => postMessage({ type: 'progress', text });
let handle = null;

const ready = (async () => {
  progress('Loading the Python runtime (Pyodide)…');
  const { loadPyodide, indexURL } = await importPyodide();
  const py = await loadPyodide({ indexURL });
  progress('Loading numpy, scipy and scikit-learn…');
  await py.loadPackage(['numpy', 'scipy', 'scikit-learn']);
  progress('Loading the MineShield model and code…');
  const base = new URL('py/', self.location.href);
  const files = await (await fetch(new URL('manifest.json', base))).json();
  await Promise.all(files.map(async (f) => {
    const r = await fetch(new URL(f, base));
    if (!r.ok) throw new Error(`could not load py/${f} (HTTP ${r.status})`);
    const data = new Uint8Array(await r.arrayBuffer());
    const path = `${APP_DIR}/${f}`;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
    py.FS.writeFile(path, data);
  }));
  progress('Starting the simulated face…');
  py.runPython(`
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ${JSON.stringify(APP_DIR)})
from mineshield import webapi
webapi.init()
`);
  handle = py.globals.get('webapi').handle;
  postMessage({ type: 'ready' });
})().catch((e) => {
  postMessage({ type: 'fatal', text: String(e && e.message ? e.message : e) });
  throw e;
});

// Requests are handled one at a time, in arrival order.
let chain = Promise.resolve();
self.onmessage = (ev) => {
  const { id, method, url, body } = ev.data;
  chain = chain.then(async () => {
    try {
      await ready;
      const out = JSON.parse(handle(method, url, body === undefined ? null : JSON.stringify(body)));
      postMessage({ id, status: out.status, kind: out.type, body: out.body });
    } catch (e) {
      postMessage({ id, status: 0, kind: 'json', body: { detail: `In-browser backend failed: ${e && e.message ? e.message : e}` } });
    }
  });
};
