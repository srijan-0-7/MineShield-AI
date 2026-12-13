"""The HTTP API (docs/API_CONTRACT.md) without a web server, for running in the browser (Pyodide).

``handle(method, path, body_json)`` takes what the frontend would send to the FastAPI server and
returns a JSON string ``{"status": int, "type": "json" | "text", "body": ...}``. It mirrors
``mineshield.api`` endpoint by endpoint (same engine calls, same validation rules and error codes)
but imports neither FastAPI nor pydantic, so it runs where only numpy/scipy/scikit-learn exist.

Not available in the browser: re-running the evaluation (it takes minutes of CPU); the saved
results in ``data/eval_results.json`` are served instead.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .config import load_config
from .engine import WINDOW_DEFAULT_S, LiveEngine, get_model, json_clean
from .evaluation import RESULTS_PATH, load_results
from .physics import piston_area_m2
from .research import load_or_compute_calibration
from .simulator import EVENT_TYPES
from .telemetry import TelemetryValidator

NO_RESULTS = {"available": False, "message": "No saved evaluation results (data/eval_results.json)."}

_cfg: dict | None = None
_engine: LiveEngine | None = None
_config_payload: dict | None = None


class _HTTPError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def init() -> dict[str, Any]:
    """Load config, model and calibration and start the live engine (idempotent)."""
    global _cfg, _engine, _config_payload
    if _engine is None:
        from . import __version__
        cfg = load_config()
        model = get_model(cfg)
        calib = load_or_compute_calibration(cfg)
        eng = LiveEngine(cfg, model, calib=calib)
        eng.reset(seed=cfg["defaults"]["seed"])
        _config_payload = {
            "version": cfg.get("version", __version__),
            "units": cfg["units"],
            "limits": cfg["limits"],
            "piston_area_m2": round(float(piston_area_m2(float(cfg["piston_bore_m"]))), 4),
            "defaults": cfg["defaults"],
            "ranges": cfg["ranges"],
            "speeds": cfg["speeds"],
            "poll_ms": cfg["poll_ms"],
            "event_types": [dict(e) for e in EVENT_TYPES],
            "disclaimer": cfg["disclaimer"],
        }
        _cfg, _engine = cfg, eng
    return {"ok": True, "h": _engine.pipeline.research.h if _engine.pipeline.research is not None else None}


# ----------------------------------------------------------------------------- validation
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool))


def _obj(body: Any, allowed: dict[str, str], required: tuple[str, ...] = ()) -> dict[str, Any]:
    """Strict body check like the pydantic models in ``mineshield.api`` (extra keys forbidden,
    booleans and numeric strings rejected)."""
    if body is None:
        body = {}
    if not isinstance(body, dict):
        raise _HTTPError(422, "request body: Input should be a valid dictionary")
    errs = []
    for k in body:
        if k not in allowed:
            errs.append(f"{k}: Extra inputs are not permitted")
    for k in required:
        if body.get(k) is None:
            errs.append(f"{k}: Field required")
    out = {}
    for k, kind in allowed.items():
        v = body.get(k)
        if v is None:
            continue
        ok = _is_int(v) if kind == "int" else _is_num(v) if kind == "num" else isinstance(v, str)
        if not ok:
            want = {"int": "a valid integer", "num": "a valid number", "str": "a valid string"}[kind]
            errs.append(f"{k}: Input should be {want}")
        else:
            out[k] = float(v) if kind == "num" else v
    if errs:
        raise _HTTPError(422, "; ".join(errs))
    return out


# ----------------------------------------------------------------------------- dispatch
def _route(method: str, path: str, query: dict[str, str], body: Any) -> tuple[str, Any]:
    eng, cfg = _engine, _cfg
    if method == "GET" and path == "/api/config":
        return "json", _config_payload
    if method == "POST" and path == "/api/sim/reset":
        params = _obj(body, {"seed": "int", "n_shields": "int", "legs_per_shield": "int", "noise_bar": "num",
                             "load_trend_bar_per_h": "num", "weighting_bar": "num"})
        try:
            return "json", {"ok": True, "sim": eng.reset(**params)}
        except ValueError as exc:
            raise _HTTPError(422, str(exc)) from None
    if method == "POST" and path == "/api/sim/step":
        b = _obj(body, {"steps": "int", "shield": "str", "window_s": "num"})
        steps = b.get("steps", 1)
        if not 1 <= steps <= 60:
            raise _HTTPError(422, "steps: Input should be between 1 and 60")
        try:
            return "json", eng.step_state(steps, b.get("shield"), b.get("window_s", WINDOW_DEFAULT_S))
        except ValueError as exc:
            raise _HTTPError(422, str(exc)) from None
    if method == "POST" and path == "/api/sim/inject":
        b = _obj(body, {"type": "str", "shield": "str", "leg": "int", "magnitude": "num", "duration_s": "num"},
                 required=("type", "shield"))
        try:
            ev = eng.inject(b["type"], b["shield"], leg=b.get("leg"), magnitude=b.get("magnitude"),
                            duration_s=b.get("duration_s"))
        except ValueError as exc:
            raise _HTTPError(422, str(exc)) from None
        return "json", json_clean(ev)
    if method == "GET" and path == "/api/state":
        try:
            window_s = float(query.get("window_s", WINDOW_DEFAULT_S))
        except ValueError:
            raise _HTTPError(422, "window_s: Input should be a valid number") from None
        return "json", eng.state(query.get("shield", "S01"), window_s)
    if method == "GET" and path.startswith("/api/alerts/"):
        aid = unquote(path[len("/api/alerts/"):])
        try:
            return "json", eng.alert_detail(aid)
        except KeyError:
            raise _HTTPError(404, f"Unknown alert id {aid!r}") from None
    if method == "GET" and path == "/api/research/info":
        return "json", eng.research_info()
    if method == "GET" and path == "/api/research/cycles":
        return "json", eng.cycles_summary()
    if method == "GET" and path == "/api/research/roofmap":
        return "json", eng.roofmap()
    if method == "GET" and path == "/api/evaluation":
        data = load_results(RESULTS_PATH)
        return "json", data if data is not None else dict(NO_RESULTS)
    if method == "POST" and path == "/api/evaluation/run":
        raise _HTTPError(501, "Re-running the evaluation needs the Python server (python run.py); "
                              "this in-browser version shows the saved results of the full run.")
    if method == "GET" and path == "/api/export/experiment.json":
        return "json", eng.export_experiment()
    if method == "GET" and path == "/api/export/telemetry.csv":
        return "text", "".join(eng.iter_csv())
    if method == "POST" and path == "/api/ingest/validate":
        if not isinstance(body, dict) or not isinstance(body.get("readings"), list):
            raise _HTTPError(422, "readings: Field required")
        validator = TelemetryValidator(eng.channel_ids, cfg["limits"])
        accepted, rejected = validator.validate(body["readings"])
        return "json", json_clean({"accepted": len(accepted), "rejected": rejected})
    raise _HTTPError(404, "Not Found")


def handle(method: str, url: str, body_json: str | None = None) -> str:
    """One request -> JSON string {"status", "type", "body"}."""
    try:
        if _engine is None:
            init()
        parts = urlsplit(url)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        try:
            body = json.loads(body_json) if body_json else None
        except ValueError:
            raise _HTTPError(422, "request body is not valid JSON") from None
        kind, payload = _route(method.upper(), parts.path, query, body)
        if kind == "text":
            return json.dumps({"status": 200, "type": "text", "body": payload})
        return json.dumps({"status": 200, "type": "json", "body": payload}, allow_nan=False, separators=(",", ":"))
    except _HTTPError as exc:
        return json.dumps({"status": exc.status, "type": "json", "body": {"detail": exc.detail}})
    except Exception as exc:  # unexpected: report like a 500 instead of killing the worker
        import traceback
        traceback.print_exc()
        return json.dumps({"status": 500, "type": "json", "body": {"detail": f"{type(exc).__name__}: {exc}"}})
