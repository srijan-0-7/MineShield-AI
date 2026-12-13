"""Digital-twin recalibration: identify the physics model from a site's own normal telemetry.

The Kalman filter assumes the engineering setting curve

    y(tau) = P_set * e(tau) + L * (1 - e(tau)),   e(tau) = exp(-(tau - tau_hyd)+ / tau_load)

with ``tau`` the time since the shield was set. On a real face ``tau_load`` and the sensor noise
are unknown and differ from the defaults. This module estimates them from an hour or two of
normal operation and returns a recalibrated configuration; the CUSUM threshold is then
re-derived on the recalibrated twin (``research.compute_calibration``), which is
simulation-based calibration: the simulator is tuned to the site, and the detector's error
rates are set on the tuned simulator.

Estimators:

* ``tau_load``: profile least squares. For a fixed ``tau_load`` the curve is linear in
  (P_set, L) for every setting segment, so the segment's best fit is closed-form; the pooled
  residual sum of squares is minimised over a log grid of ``tau_load`` and refined by a
  parabola through the three best grid points.
* ``noise_bar``: median absolute second difference of loaded-phase samples,
  ``sd = 1.4826 * MAD(d2) / sqrt(6)`` (``d2 = y_k - 2 y_{k-1} + y_{k-2}`` has variance 6 s^2 for
  white noise and removes level and linear trend).
* ``p_set``: median fitted setting pressure (reported, informational).

No ground truth is used. ``recovery_test`` checks the estimator on the simulator, where the
true parameters are known.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import numpy as np

_SETTING = "setting"
_LOADED = "loaded"
_LAG_SKIP_S = 12.0


def _segments(values: np.ndarray, states: Sequence[Sequence[str]], tis: np.ndarray, setting_s: float,
              max_tau_s: float, legs: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cut (tau, y) segments per channel: from the start of a setting phase through the loaded
    phase, up to ``max_tau_s`` after setting."""
    T, C = values.shape
    S = C // legs
    out = []
    for i in range(S):
        cur_tau: list[float] = []
        cur_idx: list[int] = []
        for k in range(T):
            st = states[k][i]
            tau = tis[k, i] if st == _SETTING else setting_s + tis[k, i] if st == _LOADED else math.nan
            if not math.isfinite(tau) or tau > max_tau_s or (cur_tau and tau < cur_tau[-1]):
                if len(cur_tau) >= 60 and cur_tau[0] <= 5.0:
                    out.extend(_channel_segments(values, cur_idx, cur_tau, i, legs))
                cur_tau, cur_idx = [], []
                if not math.isfinite(tau) or tau > max_tau_s:
                    continue
            cur_tau.append(float(tau))
            cur_idx.append(k)
        if len(cur_tau) >= 60 and cur_tau[0] <= 5.0:
            out.extend(_channel_segments(values, cur_idx, cur_tau, i, legs))
    return out


def _channel_segments(values, idx, taus, shield, legs):
    tau = np.asarray(taus)
    segs = []
    # the first seconds are the hydraulic lag from the lowered pressure up to P_set (a jump of
    # ~200 bar); they carry no information on tau_load and would dominate the squared error
    keep = tau >= _LAG_SKIP_S
    for l in range(legs):
        y = values[idx, shield * legs + l]
        ok = np.isfinite(y) & keep
        if ok.sum() >= 60:
            segs.append((tau[ok], y[ok]))
    return segs


def _profile_sse(segs, tau_load: float, tau_hyd: float) -> tuple[float, list[float]]:
    sse = 0.0
    psets = []
    for tau, y in segs:
        e = np.exp(-np.maximum(tau - tau_hyd, 0.0) / tau_load)
        X = np.column_stack([e, 1.0 - e])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        sse += float(r @ r)
        psets.append(float(coef[0]))
    return sse, psets


def identify(values: np.ndarray, states: Sequence[Sequence[str]], tis: np.ndarray, cfg: dict,
             legs_per_shield: int) -> dict[str, Any]:
    """Estimate ``tau_load_s``, ``noise_bar`` and ``p_set_bar`` from normal telemetry.

    ``values``: (T, C) pressures in bar (NaN = missing); ``states``: T lists of per-shield
    operating states; ``tis``: (T, S) time in state (s).
    """
    sc = cfg["simulator"]
    values = np.asarray(values, dtype=float)
    tis = np.asarray(tis, dtype=float)
    setting_s, tau_hyd = float(sc["setting_s"]), float(sc["tau_hyd_s"])
    segs = _segments(values, states, tis, setting_s, max_tau_s=setting_s + 240.0, legs=legs_per_shield)
    if len(segs) < 4:
        raise ValueError(f"need at least 4 complete setting segments, found {len(segs)}")

    grid = np.exp(np.linspace(math.log(8.0), math.log(300.0), 48))
    sse = np.array([_profile_sse(segs, g, tau_hyd)[0] for g in grid])
    j = int(np.clip(np.argmin(sse), 1, grid.size - 2))
    # parabola in log(tau) through the three best points
    x = np.log(grid[j - 1:j + 2])
    a, b, _c = np.polyfit(x, sse[j - 1:j + 2], 2)
    x_hat = -b / (2 * a) if a > 0 else math.log(grid[j])
    tau_hat = float(np.clip(math.exp(x_hat), grid[0], grid[-1]))
    sse_hat, psets = _profile_sse(segs, tau_hat, tau_hyd)
    n_obs = sum(len(y) for _t, y in segs)
    # curvature of the profile gives an approximate standard error (Gaussian likelihood)
    sigma2 = sse_hat / max(n_obs - 2 * len(segs) - 1, 1)
    se_log = math.sqrt(max(2 * sigma2 / (2 * a), 0.0)) if a > 0 else float("nan")

    # noise from loaded-phase second differences
    d2s = []
    S = tis.shape[1]
    for i in range(S):
        loaded = np.array([states[k][i] == _LOADED for k in range(len(states))])
        for l in range(legs_per_shield):
            y = values[:, i * legs_per_shield + l]
            d2 = y[2:] - 2 * y[1:-1] + y[:-2]
            m = loaded[2:] & loaded[1:-1] & loaded[:-2] & np.isfinite(d2)
            d2s.append(d2[m])
    d2 = np.concatenate(d2s) if d2s else np.array([])
    noise = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / math.sqrt(6.0)) if d2.size > 100 else float("nan")

    return {
        "tau_load_s": round(tau_hat, 2),
        "tau_load_se_rel": round(se_log, 4) if math.isfinite(se_log) else None,
        "noise_bar": round(noise, 3),
        "p_set_bar": round(float(np.median(psets)), 1),
        "segments": len(segs),
        "samples": int(n_obs),
        "profile": {"tau_s": [round(float(g), 2) for g in grid], "sse": [float(s) for s in sse]},
    }


def recalibrated_cfg(cfg: dict, est: dict[str, Any]) -> dict:
    """Configuration of the recalibrated twin: the identified setting-curve constant and sensor
    noise replace the defaults; the research calibration fingerprint changes accordingly."""
    c = copy.deepcopy(cfg)
    c["simulator"]["tau_load_s"] = float(est["tau_load_s"])
    if est.get("noise_bar") and math.isfinite(est["noise_bar"]):
        c["defaults"]["noise_bar"] = float(round(est["noise_bar"], 2))
    return c


def record_normal(cfg: dict, seed: int, duration_s: float, sim_kwargs: dict | None = None):
    """Run the simulator without events and return (values, states, tis, legs) as the twin would
    receive them from the telemetry path."""
    from .simulator import FaceSimulator
    from .telemetry import TelemetryValidator, frame_to_readings, readings_to_vector

    kw = dict(sim_kwargs or {})
    sim = FaceSimulator(cfg, int(seed), **kw)
    val = TelemetryValidator(sim.channel_ids, cfg["limits"])
    n = int(round(duration_s / float(cfg["simulator"]["dt_s"])))
    V, ST, TI = [], [], []
    for _ in range(n):
        fr = sim.step()
        acc, _ = val.validate(frame_to_readings(fr, sim))
        v, _q = readings_to_vector(acc, sim.channel_ids)
        V.append(v)
        ST.append(list(fr.states))
        TI.append(np.asarray(fr.time_in_state, dtype=float))
    return np.asarray(V), ST, np.asarray(TI), sim.legs_per_shield


def recovery_test(cfg: dict, truths: Sequence[float] = (30.0, 45.0, 70.0, 100.0), seed: int = 7100,
                  duration_s: float = 3600.0) -> list[dict[str, float]]:
    """Identify ``tau_load`` on simulated faces whose true value is known."""
    out = []
    d = cfg["defaults"]
    for k, tr in enumerate(truths):
        c = copy.deepcopy(cfg)
        c["simulator"]["tau_load_s"] = float(tr)
        V, ST, TI, L = record_normal(c, seed + k, duration_s,
                                     {"n_shields": int(d["n_shields"]), "legs_per_shield": int(d["legs_per_shield"]),
                                      "noise_bar": float(d["noise_bar"])})
        est = identify(V, ST, TI, cfg, L)
        out.append({"true_tau_load_s": tr, "est_tau_load_s": est["tau_load_s"],
                    "true_noise_bar": float(d["noise_bar"]), "est_noise_bar": est["noise_bar"]})
    return out


if __name__ == "__main__":     # python -m mineshield.calibrate
    import json

    from .config import load_config

    for row in recovery_test(load_config()):
        print(json.dumps(row))
