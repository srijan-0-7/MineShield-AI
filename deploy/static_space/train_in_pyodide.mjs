// Train and save data/model.pkl inside Pyodide (the browser's Python), so the pickle matches the
// scikit-learn version the static Space loads. Usage (from the repo root):
//   npm install --no-save --no-package-lock pyodide@314.0.8   (once, in the repo root;
//   node_modules/ is git-ignored; keep the version equal to frontend/pyworker.js)
//   node deploy/static_space/train_in_pyodide.mjs <output-dir>
// Writes <output-dir>/data/model.pkl.
import { loadPyodide } from 'pyodide';
import fs from 'node:fs';
import path from 'node:path';

const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..', '..');
const out = path.resolve(process.argv[2] || 'static_space_build');
fs.mkdirSync(path.join(out, 'data'), { recursive: true });

const py = await loadPyodide();
await py.loadPackage(['numpy', 'scipy', 'scikit-learn']);
py.FS.mkdirTree('/repo');
py.FS.mount(py.FS.filesystems.NODEFS, { root: repo }, '/repo');
py.FS.mkdirTree('/out');
py.FS.mount(py.FS.filesystems.NODEFS, { root: out }, '/out');
py.runPython(`
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/repo")
from mineshield.config import load_config
from mineshield.engine import get_model
import os, sklearn
if os.path.exists("/out/data/model.pkl"):
    os.remove("/out/data/model.pkl")  # always retrain: a CPython pickle would not load in Pyodide
get_model(load_config(), "/out/data/model.pkl")
print("model.pkl written with scikit-learn", sklearn.__version__)
`);
