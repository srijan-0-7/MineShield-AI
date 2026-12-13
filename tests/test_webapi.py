"""The server-free API bridge used by the in-browser (Pyodide) build mirrors the HTTP contract."""
import json

import pytest

from mineshield import webapi


def call(method, url, body=None):
    r = json.loads(webapi.handle(method, url, json.dumps(body) if body is not None else None))
    return r["status"], r["body"]


@pytest.fixture(scope="module", autouse=True)
def _init():
    webapi.init()


def test_config_and_reset_validation():
    s, cfg = call("GET", "/api/config")
    assert s == 200 and cfg["speeds"] and cfg["event_types"]
    s, b = call("POST", "/api/sim/reset", {"seed": 42, "weighting_bar": 30})
    assert s == 200 and b["sim"]["weighting_bar"] == 30.0
    assert call("POST", "/api/sim/reset", {"seed": True})[0] == 422
    assert call("POST", "/api/sim/reset", {"bogus": 1})[0] == 422
    assert call("POST", "/api/sim/reset", {"weighting_bar": 500})[0] == 422
    assert call("POST", "/api/sim/step", {"steps": 61})[0] == 422
    assert call("POST", "/api/sim/inject", {"shield": "S01"})[0] == 422
    assert call("GET", "/api/nope")[0] == 404


def test_leak_scenario_end_to_end():
    call("POST", "/api/sim/reset", {"seed": 42})
    s, ev = call("POST", "/api/sim/inject", {"type": "leakage", "shield": "S07", "leg": 1,
                                              "magnitude": 0.8, "duration_s": 200})
    assert s == 200 and ev["id"].startswith("EV-")
    for _ in range(10):
        s, st = call("POST", "/api/sim/step", {"steps": 60, "shield": "S07", "window_s": 300})
    assert s == 200 and st["alerts"]
    aid = st["alerts"][0]["id"]
    s, d = call("GET", f"/api/alerts/{aid}")
    assert s == 200 and d["id"] == aid
    assert call("GET", "/api/alerts/AL-9999")[0] == 404
    for u in ("/api/state?shield=S03&window_s=120", "/api/research/info", "/api/research/cycles",
              "/api/research/roofmap", "/api/evaluation", "/api/export/experiment.json"):
        assert call("GET", u)[0] == 200, u
    r = json.loads(webapi.handle("GET", "/api/export/telemetry.csv"))
    assert r["type"] == "text" and r["body"].startswith("t_s,")
    assert call("POST", "/api/evaluation/run")[0] == 501
