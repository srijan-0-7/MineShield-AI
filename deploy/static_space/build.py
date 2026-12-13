"""Assemble the free Hugging Face *Static* Space: the frontend plus the Python package, run in the
visitor's browser by Pyodide (frontend/pyworker.js + mineshield/webapi.py).

Usage, from the repo root:
    python -m mineshield.evaluation              # optional: refresh data/eval_results.json
    python run.py --help >NUL                    # any run computes data/research_calibration.json
    npm install --no-save --no-package-lock pyodide@314.0.8
    node deploy/static_space/train_in_pyodide.mjs static_space_build
    python deploy/static_space/build.py static_space_build

Then upload the CONTENTS of static_space_build/ to a Space created with the "Static" SDK.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FRONTEND = ["index.html", "app.js", "api.js", "pyworker.js", "charts.js", "facesim.js", "styles.css"]
SKIP_MODULES = {"api.py", "tuning.py"}  # server and CLI only; they need FastAPI / are not used
DATA = ["eval_results.json", "research_calibration.json"]


def main(out: Path) -> None:
    model = out / "py" / "data" / "model.pkl"
    staged = out / "data" / "model.pkl"
    if staged.is_file():  # written by train_in_pyodide.mjs
        model.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged), model)
        shutil.rmtree(out / "data", ignore_errors=True)
    if not model.is_file():
        sys.exit("missing Pyodide model: run node deploy/static_space/train_in_pyodide.mjs " + str(out))
    for name in DATA:
        if not (REPO / "data" / name).is_file():
            sys.exit(f"missing data/{name}: run python run.py once (and python -m mineshield.evaluation)")

    for f in FRONTEND:
        shutil.copy2(REPO / "frontend" / f, out / f)
    html = (out / "index.html").read_text(encoding="utf-8")
    marker = '<meta name="theme-color" content="#0B0F14">'
    if 'name="mineshield-backend"' not in html:
        html = html.replace(marker, marker + '\n  <meta name="mineshield-backend" content="wasm">', 1)
    (out / "index.html").write_text(html, encoding="utf-8")

    pkg = out / "py" / "mineshield"
    shutil.rmtree(pkg, ignore_errors=True)
    pkg.mkdir(parents=True)
    for f in sorted((REPO / "mineshield").glob("*.py")):
        if f.name not in SKIP_MODULES:
            shutil.copy2(f, pkg / f.name)
    (out / "py" / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "config" / "default.json", out / "py" / "config" / "default.json")
    for name in DATA:
        shutil.copy2(REPO / "data" / name, out / "py" / "data" / name)

    root = out / "py"
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts)
    (root / "manifest.json").write_text(json.dumps(files, indent=1), encoding="utf-8")

    readme = (HERE / "README_header.md").read_text(encoding="utf-8") + (REPO / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"Static Space ready in {out} ({len(files)} Python-side files). Upload its contents.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "static_space_build").resolve())
