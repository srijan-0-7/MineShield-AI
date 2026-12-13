"""Research layer: physics-informed sequential detection (MODEL_SPEC section 11).

Everything here runs once per sample inside ``Pipeline`` and is shared by all detector heads:

1. ``LegKalmanBank`` - one scalar Kalman filter per leg channel. The measurement model is the
   engineering setting curve of the simulator spec::

       y = P_set * e(tau) + l * (1 - e(tau)) + v,   e(tau) = exp(-(tau - tau_hyd) / tau_load)

   where ``l`` (the leg's equilibrium load level, bar) is the hidden state, modelled as a random
   walk, ``tau`` is the time since the shield was set and ``v`` is measurement noise whose scale is
   estimated online from second differences (no knowledge of the simulator's noise setting).
2. A two-sided robust CUSUM on the standardised innovations ``z = nu / sqrt(S)``: Page's
   statistic ``g+ = max(0, g+ + clip(z) - k)``, ``g- = max(0, g- - clip(z) - k)``. CUSUM is the
   minimax-optimal quickest detector for a mean shift (Lorden 1971; Moustakides 1986). The threshold
   ``h`` comes from Siegmund's ARL approximation for a target false-alarm rate and is checked against
   normal calibration episodes. The change point is estimated as the last time the statistic was 0.
3. ``LeakEstimator`` - exponentially weighted regression of the loaded-phase pressure, minus the
   slope the physics model predicts, gives a first-order leakage coefficient
   ``k = -(dP/dt - dP_model/dt) / P``  [1/s] per leg: a leg-health number, not an alarm flag.
4. ``ConformalFDR`` - conformal p-values of the CUSUM statistic against normal calibration data,
   with an exponential tail (the stationary law of a reflected random walk has an exponential tail;
   for N(0,1) increments and reference k the decay rate is 2k) beyond the empirical range, followed
   by Benjamini-Hochberg across all channels at each sample. Under the global null BH controls the
   face-wide probability of any false trigger at level alpha regardless of the number of channels,
   so false alarms do not grow with face length.
5. ``isolate`` - parity-space fault isolation: binary residual evaluation against a fault-signature
   matrix (sensor fault vs. leg-hydraulic fault vs. roof-load change vs. telemetry loss).

No component sees ground truth. All numbers are illustrative and validated only on synthetic data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .features import FEATURE_INDEX, FeatureFrame
from .rules import Trigger, _make

log = logging.getLogger("mineshield")

RESEARCH_VERSION = "rs-0.1.0"
_ADVANCING, _SETTING, _LOADED = "advancing", "setting", "loaded"
_IMB = FEATURE_INDEX["imbalance_frac"]
_NB = FEATURE_INDEX["neighbor_dev_bar"]


# --------------------------------------------------------------------------- CUSUM theory
def siegmund_arl0(h: float, k: float) -> float:
    """Siegmund's approximation of the in-control average run length of a one-sided CUSUM with
    N(0,1) increments, reference value ``k`` and threshold ``h``:

        ARL0 ~ (exp(2 k b) - 2 k b - 1) / (2 k^2),   b = h + 1.166.
    """
    b = h + 1.166
    x = 2.0 * k * b
    return (math.exp(x) - x - 1.0) / (2.0 * k * k)


def siegmund_arl1(h: float, k: float, delta: float) -> float:
    """Approximate out-of-control ARL (detection delay in samples) for a mean shift ``delta``."""
    mu = delta - k
    b = h + 1.166
    if abs(mu) < 1e-9:
        return b * b
    x = -2.0 * mu * b
    return (math.exp(x) + 2.0 * mu * b - 1.0) / (2.0 * mu * mu)


def threshold_for_arl(arl0: float, k: float) -> float:
    """Smallest ``h`` with ``siegmund_arl0(h, k) >= arl0`` (bisection)."""
    lo, hi = 0.0, 200.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if siegmund_arl0(mid, k) >= arl0:
            hi = mid
        else:
            lo = mid
    return hi


# --------------------------------------------------------------------------- frame
@dataclass
class ResearchFrame:
    """Per-sample output of the research layer (arrays of shape (C,) unless noted)."""

    t: float
    active: np.ndarray          # bool: filter running (shield set and settled)
    level: np.ndarray           # filtered equilibrium load level l (bar)
    level_sd: np.ndarray        # posterior sd of l (bar)
    pred: np.ndarray            # one-step prediction of y (bar)
    z: np.ndarray               # standardised innovation
    noise_sd: np.ndarray        # online measurement-noise estimate (bar)
    g_pos: np.ndarray           # CUSUM statistics
    g_neg: np.ndarray
    onset_pos: np.ndarray       # change-point estimate (t of last zero), NaN if g == 0
    onset_neg: np.ndarray
    shift_pos: np.ndarray       # mean innovation since the change point (bar)
    shift_neg: np.ndarray
    leak_k: np.ndarray          # leakage coefficient (1/s), NaN when not estimable
    leak_z: np.ndarray          # leak_k / normal sd
    stat: np.ndarray            # max(g+, g-)
    pval: np.ndarray            # conformal p-value of stat (1 where inactive)
    fdr_reject: np.ndarray      # bool: BH rejection at this sample
    alarm: np.ndarray = None    # bool: alarm of the decision rule of this bank (restart follows)
    alarm_fixed: np.ndarray = None   # bool: fixed-threshold alarm (separate bank), if computed

    def to_channel(self, c: int) -> dict[str, Any]:
        def f(x, nd=3):
            x = float(x)
            return round(x, nd) if math.isfinite(x) else None
        return {
            "level_bar": f(self.level[c], 2), "level_sd_bar": f(self.level_sd[c], 2),
            "z": f(self.z[c]), "g_pos": f(self.g_pos[c]), "g_neg": f(self.g_neg[c]),
            "noise_sd_bar": f(self.noise_sd[c]), "leak_k_per_s": f(self.leak_k[c], 7),
            "leak_z": f(self.leak_z[c], 2), "p_value": f(self.pval[c], 7),
            "fdr_reject": bool(self.fdr_reject[c]),
        }


# --------------------------------------------------------------------------- Kalman + CUSUM
class LegKalmanBank:
    """Vectorised scalar Kalman filters (one per leg) with a robust two-sided CUSUM."""

    def __init__(self, n_shields: int, legs: int, cfg: dict, h: float | None = None):
        rc = cfg["research"]
        sc = cfg["simulator"]
        self.S, self.L = int(n_shields), int(legs)
        self.C = self.S * self.L
        self.dt = float(sc["dt_s"])
        self.p_set = float(cfg["limits"]["setting_bar"])
        self.yield_bar = float(cfg["limits"]["yield_bar"])
        self.tau_load = float(sc["tau_load_s"])
        self.tau_hyd = float(sc["tau_hyd_s"])
        self.setting_s = float(sc["setting_s"])
        self.skip_setting_s = float(rc["skip_setting_s"])
        self.q = float(rc["q_level_bar2_per_s"]) * self.dt
        self.q_T = float(rc["q_transient_bar2_per_s"]) * self.dt
        self.phi = math.exp(-self.dt / float(rc["transient_tau_s"]))
        self.k = float(rc["cusum_k"])
        self.clip = float(rc["cusum_clip"])
        self.gate = float(rc["update_gate_z"])
        self.noise0 = float(rc["noise_prior_bar"])
        self.noise_floor = float(rc["noise_floor_bar"])
        self.noise_alpha = self.dt / float(rc["noise_window_s"])
        self.level_prior_sd = float(rc["level_prior_sd_bar"])
        self.restart_var = float(rc["restart_level_sd_bar"]) ** 2
        self.h = float(h) if h is not None else self.theory_h(cfg)
        self._shield_of = np.arange(self.C) // self.L
        self.reset()

    @staticmethod
    def theory_h(cfg: dict) -> float:
        """Threshold from Siegmund's formula for the configured target false-alarm rate on the
        default face (alarms per hour spread over all default channels, one-sided tests x 2)."""
        rc = cfg["research"]
        d = cfg["defaults"]
        channels = int(d["n_shields"]) * int(d["legs_per_shield"])
        per_channel_per_h = float(rc["target_false_alarms_per_h"]) / channels / 2.0
        arl0 = 3600.0 / float(cfg["simulator"]["dt_s"]) / per_channel_per_h
        return threshold_for_arl(arl0, float(rc["cusum_k"]))

    def reset(self) -> None:
        C = self.C
        self.active = np.zeros(C, dtype=bool)
        self.level = np.full(C, np.nan)
        self.P = np.full(C, np.nan)
        self.T = np.zeros(C)
        self.P12 = np.zeros(C)
        self.P22 = np.zeros(C)
        self.noise = np.full(C, self.noise0)
        self.g_pos = np.zeros(C)
        self.g_neg = np.zeros(C)
        self.on_pos = np.full(C, np.nan)
        self.on_neg = np.full(C, np.nan)
        self.sum_pos = np.zeros(C)
        self.n_pos = np.zeros(C)
        self.sum_neg = np.zeros(C)
        self.n_neg = np.zeros(C)
        self._h1 = np.full(C, np.nan)     # y[t-1]
        self._h2 = np.full(C, np.nan)     # y[t-2]
        self.z = np.full(C, np.nan)
        self.pred = np.full(C, np.nan)
        self.last_t = 0.0

    def _tau(self, states: Sequence[str], tis: np.ndarray) -> np.ndarray:
        """Time since setting began, per shield (NaN while advancing)."""
        tau = np.full(self.S, np.nan)
        for i, s in enumerate(states):
            if s == _SETTING:
                tau[i] = tis[i]
            elif s == _LOADED:
                tau[i] = self.setting_s + tis[i]
        return tau

    def update(self, t: float, y: np.ndarray, states: Sequence[str], tis: np.ndarray) -> None:
        self.last_t = t
        y = np.asarray(y, dtype=float)
        valid = np.isfinite(y)

        # online noise scale from second differences (removes level and linear trend)
        d2 = y - 2.0 * self._h1 + self._h2
        ok = valid & np.isfinite(d2)
        if ok.any():
            a = np.abs(d2[ok]) * 1.2533 / math.sqrt(6.0)          # E|N(0,s^2)| = s*sqrt(2/pi)
            a = np.minimum(a, 5.0 * self.noise[ok])
            self.noise[ok] += self.noise_alpha * (a - self.noise[ok])
        self._h2 = self._h1
        self._h1 = np.where(valid, y, np.nan)
        R = np.maximum(self.noise, self.noise_floor) ** 2

        tau_s = self._tau(states, tis)
        tau = tau_s[self._shield_of]
        run = np.isfinite(tau) & (tau >= self.skip_setting_s)
        e = np.exp(-np.maximum(np.nan_to_num(tau, nan=0.0) - self.tau_hyd, 0.0) / self.tau_load)
        hgain = 1.0 - e

        # (re)start filters on channels that just became runnable
        start = run & ~self.active & valid
        if start.any():
            hs = np.maximum(hgain[start], 0.2)
            self.level[start] = self.p_set + (y[start] - self.p_set) / hs     # invert y = P_set e + l h
            self.T[start] = 0.0
            self.P[start] = (np.sqrt(R[start]) / hs) ** 2 + self.level_prior_sd ** 2
            self.P12[start] = 0.0
            self.P22[start] = self.q_T
            self._clear_cusum(start)
        stop = ~run
        if stop.any():
            self.level[stop] = np.nan
            self.T[stop] = 0.0
            self.P[stop] = np.nan
            self._clear_cusum(stop)
        self.active = run & (self.active | start)

        # predict: l' = l, T' = phi T (normal roof-load transients are part of the nominal model)
        act = self.active
        phi = self.phi
        self.T[act] *= phi
        self.P[act] += self.q
        self.P12[act] *= phi
        self.P22[act] = phi * phi * self.P22[act] + self.q_T
        pred = np.full(self.C, np.nan)
        load = self.level + self.T
        pred[act] = self.p_set * e[act] + load[act] * hgain[act]
        pred[act] = np.where(load[act] > self.p_set, pred[act], self.p_set)
        nu = y - pred
        S = hgain * hgain * (self.P + 2.0 * self.P12 + self.P22) + R
        z = nu / np.sqrt(S)
        upd = act & valid & ~start & (y < self.yield_bar - 3.0)     # yield valve censors the top
        z = np.where(upd, z, np.nan)
        self.z, self.pred = z, pred

        # Kalman update, gated against outliers (spikes must not drag the state)
        inl = upd & (np.abs(z) <= self.gate)
        if inl.any():
            hg = hgain[inl]
            a = self.P[inl] + self.P12[inl]
            b = self.P12[inl] + self.P22[inl]
            K1 = hg * a / S[inl]
            K2 = hg * b / S[inl]
            self.level[inl] += K1 * nu[inl]
            self.T[inl] += K2 * nu[inl]
            self.P[inl] -= K1 * hg * a
            self.P12[inl] -= K1 * hg * b
            self.P22[inl] -= K2 * hg * b

        # robust two-sided CUSUM with change-point tracking
        zc = np.clip(np.nan_to_num(z, nan=0.0), -self.clip, self.clip)
        zc[~upd] = 0.0
        gp = np.maximum(0.0, self.g_pos + zc - self.k)
        gn = np.maximum(0.0, self.g_neg - zc - self.k)
        gp[~act] = 0.0
        gn[~act] = 0.0
        newp = (gp > 0) & (self.g_pos == 0)
        newn = (gn > 0) & (self.g_neg == 0)
        self.on_pos[newp] = t
        self.on_neg[newn] = t
        self.sum_pos[newp] = 0.0
        self.n_pos[newp] = 0.0
        self.sum_neg[newn] = 0.0
        self.n_neg[newn] = 0.0
        nuz = np.where(upd, nu, 0.0)
        self.sum_pos += np.where(gp > 0, nuz, 0.0)
        self.n_pos += (gp > 0) & upd
        self.sum_neg += np.where(gn > 0, nuz, 0.0)
        self.n_neg += (gn > 0) & upd
        self.on_pos[gp == 0] = np.nan
        self.on_neg[gn == 0] = np.nan
        self.g_pos, self.g_neg = gp, gn

    def restart(self, m: np.ndarray) -> None:
        """Restart after an alarm: clear the CUSUM and inflate the level variance so the filter
        re-learns the new level quickly (a persisting change alarms again)."""
        if not m.any():
            return
        self._clear_cusum(m)
        self.P[m] += self.restart_var

    def _clear_cusum(self, m: np.ndarray) -> None:
        self.g_pos[m] = 0.0
        self.g_neg[m] = 0.0
        self.on_pos[m] = np.nan
        self.on_neg[m] = np.nan

    def shifts(self) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            sp = np.where(self.n_pos > 0, self.sum_pos / np.maximum(self.n_pos, 1), np.nan)
            sn = np.where(self.n_neg > 0, self.sum_neg / np.maximum(self.n_neg, 1), np.nan)
        sp[self.g_pos == 0] = np.nan
        sn[self.g_neg == 0] = np.nan
        return sp, sn


# --------------------------------------------------------------------------- leak estimator
class LeakEstimator:
    """Exponentially weighted loaded-phase slope minus the physics-model slope, per leg.

    ``k = -(b_obs - b_model) / mean(P)`` with ``b_model = (l - P_set) * e(tau) / tau_load``.
    Under a first-order laminar leakage model ``dP/dt = -k P`` this is the leak coefficient.
    """

    def __init__(self, n_shields: int, legs: int, cfg: dict, normal_sd: float | None = None):
        rc = cfg["research"]
        self.S, self.L = int(n_shields), int(legs)
        self.C = self.S * self.L
        self.lam = math.exp(-float(cfg["simulator"]["dt_s"]) / float(rc["leak_window_s"]))
        self.min_loaded_s = float(rc["leak_min_loaded_s"])
        self.min_weight = float(rc["leak_min_weight"])
        self.tau_load = float(cfg["simulator"]["tau_load_s"])
        self.tau_hyd = float(cfg["simulator"]["tau_hyd_s"])
        self.setting_s = float(cfg["simulator"]["setting_s"])
        self.p_set = float(cfg["limits"]["setting_bar"])
        self.normal_sd = float(normal_sd) if normal_sd else float(rc["leak_normal_sd_prior"])
        self._shield_of = np.arange(self.C) // self.L
        self.reset()

    def reset(self) -> None:
        C = self.C
        self.W = np.zeros(C)
        self.St = np.zeros(C)
        self.Stt = np.zeros(C)
        self.Sy = np.zeros(C)
        self.Sty = np.zeros(C)
        self.Sm = np.zeros(C)
        self.t0 = np.full(C, np.nan)
        self.k = np.full(C, np.nan)

    def update(self, t: float, y: np.ndarray, states: Sequence[str], tis: np.ndarray,
               level: np.ndarray) -> np.ndarray:
        loaded = np.array([s == _LOADED for s in states])[self._shield_of]
        tis_c = np.asarray(tis, dtype=float)[self._shield_of]
        use = loaded & (tis_c >= self.min_loaded_s) & np.isfinite(y) & np.isfinite(level)
        off = ~(loaded & (tis_c >= self.min_loaded_s))
        if off.any():
            for arr in (self.W, self.St, self.Stt, self.Sy, self.Sty, self.Sm):
                arr[off] = 0.0
            self.t0[off] = np.nan
            self.k[off] = np.nan
        newr = use & np.isnan(self.t0)
        self.t0[newr] = t
        lam = self.lam
        for arr in (self.W, self.St, self.Stt, self.Sy, self.Sty, self.Sm):
            arr[use] *= lam
        tt = np.where(use, t - np.nan_to_num(self.t0), 0.0)
        yy = np.where(use, y, 0.0)
        tau = self.setting_s + tis_c
        e = np.exp(-np.maximum(tau - self.tau_hyd, 0.0) / self.tau_load)
        bm = np.where(use, np.maximum(np.nan_to_num(level) - self.p_set, 0.0) * e / self.tau_load, 0.0)
        self.W += use
        self.St += tt
        self.Stt += tt * tt
        self.Sy += yy
        self.Sty += tt * yy
        self.Sm += bm
        den = self.W * self.Stt - self.St ** 2
        ok = (self.W >= self.min_weight) & (den > 1e-9)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (self.W * self.Sty - self.St * self.Sy) / den
            ybar = self.Sy / self.W
            bmod = self.Sm / self.W
            k = -(b - bmod) / ybar
        self.k = np.where(ok, k, np.nan)
        return self.k

    def zscores(self) -> np.ndarray:
        return self.k / self.normal_sd


# --------------------------------------------------------------------------- conformal FDR
class ConformalFDR:
    """Conformal p-values of a scalar statistic + Benjamini-Hochberg across channels.

    ``calibration`` is a 1-D array of the statistic on normal data (active channels only).
    For ``s`` above the ``tail_quantile`` of the calibration data, the p-value uses an exponential
    tail ``p = p_u * exp(-theta (s - u))`` fitted by maximum likelihood to the exceedances.
    """

    def __init__(self, calibration: np.ndarray, alpha: float, tail_quantile: float = 0.99):
        cal = np.sort(np.asarray(calibration, dtype=float))
        cal = cal[np.isfinite(cal)]
        if cal.size < 100:
            raise ValueError("need at least 100 calibration values")
        self.cal = cal
        self.n = cal.size
        self.alpha = float(alpha)
        self.u = float(np.quantile(cal, tail_quantile))
        exc = cal[cal > self.u] - self.u
        self.p_u = (1.0 + exc.size) / (self.n + 1.0)
        self.theta = 1.0 / float(exc.mean()) if exc.size >= 10 and exc.mean() > 0 else 1.0

    def pvalues(self, s: np.ndarray, active: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        ge = self.n - np.searchsorted(self.cal, s, side="left")
        p_emp = (1.0 + ge) / (self.n + 1.0)
        p_tail = self.p_u * np.exp(-self.theta * np.maximum(s - self.u, 0.0))
        p = np.where(s > self.u, np.minimum(p_emp, p_tail), p_emp)
        return np.where(active, p, 1.0)

    def bh(self, p: np.ndarray, active: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(active)
        rej = np.zeros(p.shape[0], dtype=bool)
        m = idx.size
        if m == 0:
            return rej
        pa = p[idx]
        order = np.argsort(pa)
        thr = self.alpha * np.arange(1, m + 1) / m
        passed = np.flatnonzero(pa[order] <= thr)
        if passed.size:
            r = passed[-1]
            rej[idx[order[: r + 1]]] = True
        return rej

    def summary(self) -> dict[str, Any]:
        return {"n_calibration": int(self.n), "alpha": self.alpha, "tail_threshold": round(self.u, 3),
                "tail_rate": round(self.theta, 4), "p_at_tail": round(self.p_u, 6)}


# --------------------------------------------------------------------------- parity-space FDI
# Residual evaluation vector (per shield, around the most affected channel):
#   0 own      own channel innovation/CUSUM significant
#   1 siblings other legs of the shield significant with the same sign
#   2 legpar   leg-parity residual (imbalance) significant
#   3 nbpar    neighbour parity residual (shield vs. neighbours) significant
#   4 blockx   adjacent shields also significant (spatially extended)
#   5 flat     variance collapse / stuck output
#   6 jump     single-sample jump that returns (spike)
#   7 miss     channel missing
#   8 gwmiss   whole gateway missing
RESIDUALS = ("own", "siblings", "legpar", "nbpar", "blockx", "flat", "jump", "miss", "gwmiss")
_X = -1   # don't care
SIGNATURES: dict[str, tuple[int, ...]] = {
    #                       own sib leg nb blk flat jump miss gw
    "sensor_spike":        (_X, 0, _X, _X, 0, 0, 1, 0, 0),
    "sensor_stuck":        (_X, 0, _X, _X, 0, 1, 0, 0, 0),
    "sensor_dropout":      (0, 0, _X, _X, 0, 0, 0, 1, 0),
    "telemetry_loss":      (0, 0, _X, _X, _X, 0, 0, 1, 1),
    "leg_hydraulic_fault": (1, 0, 1, _X, 0, 0, 0, 0, 0),
    "local_roof_loading":  (1, 1, 0, 1, 0, 0, 0, 0, 0),
    "regional_roof_loading": (1, 1, 0, _X, 1, 0, 0, 0, 0),
}
HYPOTHESIS_TEXT: dict[str, str] = {
    "sensor_spike": "single-channel measurement spike (sensor or acquisition)",
    "sensor_stuck": "transducer output frozen (sensor fault)",
    "sensor_dropout": "single-channel data loss (sensor power or cabling)",
    "telemetry_loss": "gateway/network loss (telemetry)",
    "leg_hydraulic_fault": "hydraulic fault in one leg circuit (leakage, valve or uneven leg loading)",
    "local_roof_loading": "roof-load change on this shield (both legs agree, neighbours do not)",
    "regional_roof_loading": "roof-load change across adjacent shields",
}
HYPOTHESIS_CATEGORY: dict[str, str] = {
    "sensor_spike": "sensor", "sensor_stuck": "sensor", "sensor_dropout": "sensor",
    "telemetry_loss": "telemetry", "leg_hydraulic_fault": "process",
    "local_roof_loading": "process", "regional_roof_loading": "process",
}
# ground-truth event types consistent with each hypothesis (evaluation only)
HYPOTHESIS_EVENTS: dict[str, frozenset] = {
    "sensor_spike": frozenset({"sensor_spike"}),
    "sensor_stuck": frozenset({"sensor_stuck"}),
    "sensor_dropout": frozenset({"sensor_dropout"}),
    "telemetry_loss": frozenset({"telemetry_interruption"}),
    "leg_hydraulic_fault": frozenset({"leakage", "leg_imbalance"}),
    "local_roof_loading": frozenset({"gradual_rise", "pressure_spike"}),
    "regional_roof_loading": frozenset({"multi_shield_loading", "gradual_rise", "pressure_spike"}),
}


class FaultIsolator:
    """Accumulates residual-match evidence per shield with exponential forgetting."""

    def __init__(self, n_shields: int, legs: int, cfg: dict, gateway_of: Sequence[str]):
        rc = cfg["research"]
        self.S, self.L = int(n_shields), int(legs)
        self.C = self.S * self.L
        self.decay = math.exp(-float(cfg["simulator"]["dt_s"]) / float(rc["fdi_memory_s"]))
        self.z_sig = float(rc["fdi_z"])
        self.imb_sig = float(rc["fdi_imbalance_frac"])
        self.nb_sig = float(rc["fdi_neighbor_bar"])
        self.flat_run = int(rc["fdi_flat_run"])
        self.gw = list(gateway_of)
        self.hyps = list(SIGNATURES)
        self.sig = np.array([SIGNATURES[h] for h in self.hyps], dtype=int)    # (H, R)
        self.care = self.sig != _X
        # defining symptoms (signature 1) weigh double: missing one costs more than an extra one
        self.w = np.where(self.sig == 1, 2.0, 1.0) * self.care
        self.reset()

    def reset(self) -> None:
        self.evidence = np.zeros((self.S, len(self.hyps)))
        self.weight = np.zeros(self.S)
        self.last_r = np.zeros((self.S, len(RESIDUALS)), dtype=int)

    def residuals(self, ff: FeatureFrame, kb: LegKalmanBank) -> np.ndarray:
        """(S, R) binary residual evaluation; row s describes the shield's most affected channel."""
        S, L = self.S, self.L
        g = np.maximum(kb.g_pos, kb.g_neg)
        sign = np.where(kb.g_pos >= kb.g_neg, 1, -1)
        sigc = (g > 0.5 * kb.h) | (np.abs(np.nan_to_num(kb.z)) > self.z_sig)
        G = g.reshape(S, L)
        worst = np.argmax(G, axis=1)
        ch = np.arange(S) * L + worst
        own = sigc[ch]
        sgn = sign.reshape(S, L)
        sigm = sigc.reshape(S, L)
        sib = np.zeros(S, dtype=bool)
        for s in range(S):
            others = [j for j in range(L) if j != worst[s]]
            sib[s] = bool(own[s] and all(sigm[s, j] and sgn[s, j] == sgn[s, worst[s]] for j in others))
        imb = np.abs(np.nan_to_num(ff.X[ch, _IMB])) > self.imb_sig
        nb = np.abs(np.nan_to_num(ff.X[ch, _NB])) > self.nb_sig
        shield_sig = sigm.any(axis=1)
        blk = np.zeros(S, dtype=bool)
        blk[1:] |= shield_sig[:-1]
        blk[:-1] |= shield_sig[1:]
        blk &= shield_sig
        flat = (ff.flat_run.reshape(S, L) >= self.flat_run).any(axis=1)
        jump = ff.spike.reshape(S, L).any(axis=1)
        miss = (ff.missing_run.reshape(S, L) >= 1).any(axis=1)
        gwmiss = np.zeros(S, dtype=bool)
        mr = (ff.missing_run.reshape(S, L) >= 1).all(axis=1)
        for g_id in set(self.gw):
            members = [i for i in range(S) if self.gw[i] == g_id]
            if all(mr[i] for i in members):
                gwmiss[members] = True
        r = np.stack([own, sib, imb, nb, blk, flat, jump, miss, gwmiss], axis=1).astype(int)
        return r

    def update(self, ff: FeatureFrame, kb: LegKalmanBank) -> None:
        r = self.residuals(ff, kb)
        self.last_r = r
        anomalous = r[:, [0, 5, 6, 7]].any(axis=1)
        # match score: fraction of the hypothesis' determinate residuals that agree
        agree = (r[:, None, :] == self.sig[None, :, :]) * self.w[None, :, :]
        score = agree.sum(axis=2) / self.w.sum(axis=1)[None, :]
        self.evidence *= self.decay
        self.weight *= self.decay
        self.evidence[anomalous] += score[anomalous]
        self.weight[anomalous] += 1.0

    def isolate(self, shields: Sequence[int]) -> dict[str, Any] | None:
        sh = [int(s) for s in shields if 0 <= int(s) < self.S]
        if not sh:
            return None
        w = self.weight[sh].sum()
        if w <= 0:
            return None
        ev = self.evidence[sh].sum(axis=0) / w
        order = np.argsort(-ev)
        best, second = order[0], order[1]
        h = self.hyps[best]
        return {
            "hypothesis": h,
            "category": HYPOTHESIS_CATEGORY[h],
            "text": HYPOTHESIS_TEXT[h],
            "match": round(float(ev[best]), 3),
            "margin": round(float(ev[best] - ev[second]), 3),
            "runner_up": self.hyps[second],
            "scores": {self.hyps[i]: round(float(ev[i]), 3) for i in order[:4]},
            "residuals": {RESIDUALS[j]: int(self.last_r[sh, j].max()) for j in range(len(RESIDUALS))},
            "evidence_samples": round(float(w), 1),
        }


# --------------------------------------------------------------------------- layer
CUSUM_RULES = ("cusum_rise", "cusum_drop")
CUSUM_DESCRIPTIONS = {
    "cusum_rise": "Kalman-innovation CUSUM: sustained pressure above the physics-model prediction",
    "cusum_drop": "Kalman-innovation CUSUM: sustained pressure below the physics-model prediction",
}


class ResearchLayer:
    """Runs the Kalman bank, leak estimator, conformal FDR and fault isolator for one face.

    The primary bank restarts on its own decision rule: Benjamini-Hochberg rejections when a
    calibration is loaded, the fixed threshold ``h`` otherwise. With ``fixed_bank=True`` a second
    bank runs the fixed-threshold rule with its own restarts (method ``kalman_cusum``), so the two
    decision rules never reset each other's statistic.
    """

    def __init__(self, meta: Any, cfg: dict, calib: dict | None = None, fixed_bank: bool = False):
        self.cfg = cfg
        self.S, self.L = int(meta.n_shields), int(meta.legs)
        self.C = self.S * self.L
        calib = calib or {}
        self.h = float(calib.get("h_used") or LegKalmanBank.theory_h(cfg))
        self.kb = LegKalmanBank(self.S, self.L, cfg, h=self.h)
        self.kb_fixed = LegKalmanBank(self.S, self.L, cfg, h=self.h) if fixed_bank else None
        self.leak = LeakEstimator(self.S, self.L, cfg, normal_sd=calib.get("leak_normal_sd"))
        cal = calib.get("_stat_sample")
        self.fdr = ConformalFDR(cal, float(cfg["research"]["fdr_alpha"])) if cal is not None else None
        self.fdi = FaultIsolator(self.S, self.L, cfg, list(meta.gateway_of))
        self.last: ResearchFrame | None = None

    def update(self, ff: FeatureFrame) -> ResearchFrame:
        kb = self.kb
        kb.update(ff.t, ff.values, ff.states, ff.time_in_state)
        k = self.leak.update(ff.t, ff.values, ff.states, ff.time_in_state, kb.level)
        stat = np.maximum(kb.g_pos, kb.g_neg)
        if self.fdr is not None:
            p = self.fdr.pvalues(stat, kb.active)
            rej = self.fdr.bh(p, kb.active)
            alarm = rej.copy()
        else:
            p = np.ones(self.C)
            rej = np.zeros(self.C, dtype=bool)
            alarm = kb.active & (stat > self.h)
        self.fdi.update(ff, kb)
        sp, sn = kb.shifts()
        rf = ResearchFrame(
            t=ff.t, active=kb.active.copy(), level=kb.level.copy(), level_sd=np.sqrt(kb.P),
            pred=kb.pred.copy(), z=kb.z.copy(), noise_sd=kb.noise.copy(), g_pos=kb.g_pos.copy(),
            g_neg=kb.g_neg.copy(), onset_pos=kb.on_pos.copy(), onset_neg=kb.on_neg.copy(),
            shift_pos=sp, shift_neg=sn, leak_k=k.copy(), leak_z=self.leak.zscores(), stat=stat,
            pval=p, fdr_reject=rej, alarm=alarm,
        )
        kb.restart(alarm)
        if self.kb_fixed is not None:
            kf = self.kb_fixed
            kf.update(ff.t, ff.values, ff.states, ff.time_in_state)
            sf = np.maximum(kf.g_pos, kf.g_neg)
            af = kf.active & (sf > self.h)
            rf.alarm_fixed = af
            rf.stat_fixed = sf
            rf.g_pos_fixed = kf.g_pos.copy()
            rf.g_neg_fixed = kf.g_neg.copy()
            kf.restart(af)
        self.last = rf
        return rf


def cusum_triggers(rf: ResearchFrame, h: float, legs: int, fixed: bool = False) -> list[Trigger]:
    """CUSUM triggers at the alarm samples of the primary (FDR) bank, or of the fixed bank."""
    out: list[Trigger] = []
    if fixed:
        mask, gp, gn = rf.alarm_fixed, rf.g_pos_fixed, rf.g_neg_fixed
    else:
        mask, gp, gn = rf.alarm, rf.g_pos, rf.g_neg
    if mask is None:
        return out
    for c in np.flatnonzero(mask):
        if gp[c] >= gn[c]:
            out.append(_make_cusum("cusum_rise", c, legs, rf.t, gp[c], h))
        else:
            out.append(_make_cusum("cusum_drop", c, legs, rf.t, gn[c], h))
    return out


def _make_cusum(rule: str, c: int, legs: int, t: float, g: float, h: float) -> Trigger:
    return Trigger(rule=rule, category="process", shield_idx=int(c) // legs, channel_idx=int(c), t=float(t),
                   observed=float(g), threshold=float(h), unit="CUSUM", description=CUSUM_DESCRIPTIONS[rule])


# --------------------------------------------------------------------------- calibration
CALIB_PATH_NAME = "research_calibration.json"


def calibration_fingerprint(cfg: dict) -> str:
    payload = {"research": cfg["research"], "simulator": cfg["simulator"], "features": cfg["features"],
               "limits": cfg["limits"], "defaults": cfg["defaults"], "version": RESEARCH_VERSION}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def compute_calibration(cfg: dict) -> dict[str, Any]:
    """Run normal-only calibration episodes (seeds ``research.calibration_seeds``) through the
    telemetry path, collect the CUSUM statistic and leak coefficients, and derive:

    * ``h_theory`` (Siegmund, assumes i.i.d. N(0,1) innovations) and ``h_empirical``: the smallest
      h whose face-wide up-crossing rate on the calibration data meets the target false-alarm rate.
      ``h_used = h_empirical``; the theory value is reported for comparison;
    * a sample of the statistic for conformal p-values;
    * the robust normal sd of the leak coefficient.
    """
    from .features import FeatureEngine
    from .simulator import FaceSimulator
    from .telemetry import TelemetryValidator, frame_to_readings, readings_to_vector

    rc = cfg["research"]
    d = cfg["defaults"]
    S, L = int(d["n_shields"]), int(d["legs_per_shield"])
    h_theory = LegKalmanBank.theory_h(cfg)
    stats: list[np.ndarray] = []
    leaks: list[np.ndarray] = []
    upcross_grid = np.arange(2.0, 60.0, 0.25)
    up = np.zeros(upcross_grid.size)
    hours = 0.0
    n_steps = int(round(float(rc["calibration_episode_s"]) / float(cfg["simulator"]["dt_s"])))
    for seed in rc["calibration_seeds"]:
        sim = FaceSimulator(cfg, int(seed), n_shields=S, legs_per_shield=L, noise_bar=float(d["noise_bar"]),
                            load_trend_bar_per_h=float(d["load_trend_bar_per_h"]))
        val = TelemetryValidator(sim.channel_ids, cfg["limits"])
        fe = FeatureEngine(S, L, cfg)
        kb = LegKalmanBank(S, L, cfg, h=h_theory)
        le = LeakEstimator(S, L, cfg)
        prev = np.zeros(S * L)
        for _ in range(n_steps):
            fr = sim.step()
            acc, _ = val.validate(frame_to_readings(fr, sim))
            v, _q = readings_to_vector(acc, sim.channel_ids)
            ff = fe.update(fr.t, v, fr.states, fr.time_in_state)
            kb.update(ff.t, ff.values, ff.states, ff.time_in_state)
            k = le.update(ff.t, ff.values, ff.states, ff.time_in_state, kb.level)
            s = np.maximum(kb.g_pos, kb.g_neg)
            stats.append(s[kb.active])
            leaks.append(k[np.isfinite(k)])
            up += ((s[None, :] > upcross_grid[:, None]) & (prev[None, :] <= upcross_grid[:, None])).sum(axis=1)
            prev = s
        hours += n_steps * float(cfg["simulator"]["dt_s"]) / 3600.0
    rate = up / max(hours, 1e-9)                          # face-wide up-crossings per hour
    target = float(rc["target_false_alarms_per_h"])
    ok = np.flatnonzero(rate <= target)
    h_emp = float(upcross_grid[ok[0]]) if ok.size else float(upcross_grid[-1])
    allstat = np.concatenate(stats)
    rng = np.random.default_rng(0)
    max_keep = int(rc["calibration_max_values"])
    sample = allstat if allstat.size <= max_keep else rng.choice(allstat, max_keep, replace=False)
    lk = np.concatenate(leaks)
    med = float(np.median(lk)) if lk.size else 0.0
    leak_sd = float(1.4826 * np.median(np.abs(lk - med))) if lk.size else float(rc["leak_normal_sd_prior"])
    return {
        "version": RESEARCH_VERSION,
        "fingerprint": calibration_fingerprint(cfg),
        "seeds": [int(s) for s in rc["calibration_seeds"]],
        "hours": round(hours, 3),
        "h_theory": round(h_theory, 3),
        "h_empirical": round(h_emp, 3),
        "h_used": round(h_emp, 3),
        "upcrossings_per_h_at_h_used": round(float(np.interp(h_emp, upcross_grid, rate)), 4),
        "upcrossings_per_h_at_h_theory": round(float(np.interp(h_theory, upcross_grid, rate)), 4),
        "target_false_alarms_per_h": target,
        "leak_normal_sd": max(leak_sd, 1e-6),
        "leak_normal_median": med,
        "n_stat": int(allstat.size),
        "_stat_sample": sample.astype(np.float32).tolist(),
    }


def load_or_compute_calibration(cfg: dict, path: str | Path | None = None) -> dict[str, Any]:
    from .engine import DATA_DIR
    p = Path(path) if path is not None else DATA_DIR / CALIB_PATH_NAME
    if p.is_file():
        try:
            with open(p, encoding="utf-8") as fh:
                c = json.load(fh)
            if c.get("fingerprint") == calibration_fingerprint(cfg):
                c["_stat_sample"] = np.asarray(c["_stat_sample"], dtype=float)
                return c
        except Exception as exc:     # corrupt file: recompute
            log.warning("Ignoring research calibration %s (%s)", p, exc)
    log.info("Computing research calibration (normal-only seeds %s)", cfg["research"]["calibration_seeds"])
    c = compute_calibration(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(c, fh)
    tmp.replace(p)
    c["_stat_sample"] = np.asarray(c["_stat_sample"], dtype=float)
    return c


def public_calibration(c: dict | None) -> dict[str, Any] | None:
    if not c:
        return None
    return {k: v for k, v in c.items() if not k.startswith("_")}
