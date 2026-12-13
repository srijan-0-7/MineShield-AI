"""Ground-control analytics on top of the telemetry (MODEL_SPEC section 12).

* ``CycleAnalyzer`` - segments every shield's support cycle (set -> loaded -> advance) from the
  operating states, and computes the indicators used in longwall ground-control practice: setting
  pressure, final pressure, time-weighted average pressure (TWAP), the final/setting ratio and the
  loading type (rising / level / falling). Each cycle's pressure curve is resampled to a fixed grid
  and compared with the library of earlier cycles by functional PCA: Hotelling's T^2 in the first
  components plus the squared prediction error (SPE) of the residual, with robust (median + MAD)
  limits. An outlying cycle is a whole-cycle anomaly, independent of the sample-level detectors.
* ``RoofMap`` - every completed cycle gives one TWAP at (shield, retreat position); the retreat
  position is the count of observed advances times the web depth. Gaussian-process regression
  (simple kriging, separable squared-exponential kernel) interpolates a roof-load map of the
  panel with its posterior sd. The face-average TWAP along the retreat axis is searched for
  periodic main-roof weighting (peaks above a robust level, plus a least-squares periodogram), and
  the next weighting position is forecast from the mean interval.
* ``time_to_yield`` - first-passage probability of a Brownian motion with drift to the yield-valve
  pressure (inverse-Gaussian law), averaged over the drift's estimation uncertainty with
  Gauss-Hermite quadrature. It is the probability that the leg reaches yield, never a probability
  of roof failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.special import log_ndtr

_SETTING, _LOADED, _ADVANCING = "setting", "loaded", "advancing"


def _r(x: Any, nd: int = 3) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


# --------------------------------------------------------------------------- cycles
@dataclass
class Cycle:
    shield: int
    index: int                 # completed cycles of this shield so far (1-based)
    retreat_m: float           # web * observed advances at the start of the cycle
    t_start: float
    t_end: float
    p_set: float
    p_final: float
    twap: float
    ratio: float
    loading_slope: float       # bar/s over the second half of the loaded phase
    loading_type: str
    curve: np.ndarray          # resampled shield-mean pressure
    imbalance_final: float     # (max leg - min leg) / mean at the end of the cycle
    t2: float = math.nan
    spe: float = math.nan
    outlier: bool = False
    outlier_reason: str = ""

    def to_dict(self, shield_ids: Sequence[str]) -> dict[str, Any]:
        return {
            "shield": shield_ids[self.shield], "index": self.index, "retreat_m": _r(self.retreat_m, 2),
            "t_start": _r(self.t_start, 1), "t_end": _r(self.t_end, 1), "p_set_bar": _r(self.p_set, 1),
            "p_final_bar": _r(self.p_final, 1), "twap_bar": _r(self.twap, 1), "ratio": _r(self.ratio, 3),
            "loading_slope_bar_s": _r(self.loading_slope, 4), "loading_type": self.loading_type,
            "imbalance_final": _r(self.imbalance_final, 3), "t2": _r(self.t2, 2), "spe": _r(self.spe, 1),
            "outlier": bool(self.outlier), "outlier_reason": self.outlier_reason,
        }


class CycleAnalyzer:
    def __init__(self, n_shields: int, legs: int, cfg: dict):
        rc = cfg["research"]
        sc = cfg["simulator"]
        self.S, self.L = int(n_shields), int(legs)
        self.dt = float(sc["dt_s"])
        self.web = float(cfg.get("strata", {}).get("web_m", 1.0))
        self.n_points = int(rc["cycle_points"])
        self.min_lib = int(rc["cycle_min_library"])
        self.mad_k = float(rc["cycle_outlier_mad"])
        self.K = int(rc["fpca_components"])
        self.expected_len = (float(sc["cycle_s"]) - float(sc["advance_s"])) / self.dt
        self.slope_thr = 0.02
        self.reset()

    def reset(self) -> None:
        self.buf: list[list[tuple[float, str, np.ndarray]]] = [[] for _ in range(self.S)]
        self.prev_state: list[str | None] = [None] * self.S
        self.advances = np.zeros(self.S, dtype=int)
        self.count = np.zeros(self.S, dtype=int)
        self.cycles: list[Cycle] = []
        self._lib: list[np.ndarray] = []

    def update(self, t: float, values: np.ndarray, states: Sequence[str]) -> list[Cycle]:
        V = np.asarray(values, dtype=float).reshape(self.S, self.L)
        done: list[Cycle] = []
        for i, st in enumerate(states):
            prev = self.prev_state[i]
            if st == _ADVANCING and prev != _ADVANCING:
                if prev is not None and self.buf[i]:
                    c = self._finish(i)
                    if c is not None:
                        done.append(c)
                self.advances[i] += 1
                self.buf[i] = []
            elif st in (_SETTING, _LOADED):
                self.buf[i].append((t, st, V[i].copy()))
            self.prev_state[i] = st
        return done

    def _finish(self, i: int) -> Cycle | None:
        rows = self.buf[i]
        if len(rows) < 0.8 * self.expected_len or rows[0][1] != _SETTING:
            return None                    # partial cycle (run started mid-cycle or data loss)
        t = np.array([r[0] for r in rows])
        legs = np.array([r[2] for r in rows])
        with np.errstate(invalid="ignore"):
            cnt = np.isfinite(legs).sum(axis=1)
            mean = np.where(cnt > 0, np.nansum(legs, axis=1) / np.maximum(cnt, 1), np.nan)
        ok = np.isfinite(mean)
        if ok.sum() < 0.6 * len(rows):
            return None
        tt, mm = t[ok], mean[ok]
        p_set = float(np.median(mm[(tt - tt[0] >= 3) & (tt - tt[0] <= 8)])) if ((tt - tt[0]) <= 8).any() else float(mm[0])
        p_final = float(np.median(mm[-10:]))
        span = tt[-1] - tt[0]
        twap = float(np.trapezoid(mm, tt) / span) if span > 0 else float(mm.mean())
        loaded = np.array([r[1] == _LOADED for r in rows])[ok]
        lt, lm = tt[loaded], mm[loaded]
        if lt.size >= 20:
            half = lt >= lt[0] + 0.5 * (lt[-1] - lt[0])
            slope = float(np.polyfit(lt[half], lm[half], 1)[0]) if half.sum() >= 10 else math.nan
        else:
            slope = math.nan
        ltype = ("rising" if slope > self.slope_thr else "falling" if slope < -self.slope_thr else "level") \
            if math.isfinite(slope) else "unknown"
        grid = np.linspace(tt[0], tt[-1], self.n_points)
        curve = np.interp(grid, tt, mm)
        lastlegs = legs[-10:]
        with np.errstate(invalid="ignore"):
            lmean = np.nanmean(lastlegs, axis=0)
        fin = lmean[np.isfinite(lmean)]
        imb = float((fin.max() - fin.min()) / fin.mean()) if fin.size >= 2 and fin.mean() > 0 else math.nan
        self.count[i] += 1
        c = Cycle(shield=i, index=int(self.count[i]), retreat_m=float((self.advances[i]) * self.web),
                  t_start=float(tt[0]), t_end=float(tt[-1]), p_set=p_set, p_final=p_final, twap=twap,
                  ratio=p_final / p_set if p_set > 0 else math.nan, loading_slope=slope, loading_type=ltype,
                  curve=curve, imbalance_final=imb)
        self._score(c)
        self.cycles.append(c)
        if not c.outlier:
            self._lib.append(curve)
            self._lib = self._lib[-300:]
        if len(self.cycles) > 2000:
            self.cycles = self.cycles[-2000:]
        return c

    def _score(self, c: Cycle) -> None:
        """Functional PCA against the library of earlier (non-outlying) cycles."""
        if len(self._lib) < self.min_lib:
            return
        X = np.array(self._lib)
        mu = X.mean(axis=0)
        Xc = X - mu
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        K = min(self.K, Vt.shape[0])
        lam = (s[:K] ** 2) / max(X.shape[0] - 1, 1)
        lam = np.maximum(lam, 1e-6)
        comps = Vt[:K]

        def stats(x: np.ndarray) -> tuple[float, float]:
            d = x - mu
            sc = comps @ d
            res = d - comps.T @ sc
            return float(np.sum(sc * sc / lam)), float(res @ res)

        # T^2 and SPE are chi-square-like (right-skewed): robust limits on the log scale
        lib = np.log(np.maximum(np.array([stats(x) for x in X]), 1e-9))
        t2, spe = stats(c.curve)
        med = np.median(lib, axis=0)
        mad = 1.4826 * np.median(np.abs(lib - med), axis=0) + 1e-9
        lim = np.exp(med + self.mad_k * mad)
        c.t2, c.spe = t2, spe
        reasons = []
        if t2 > lim[0]:
            reasons.append(f"T² {t2:.1f} > {lim[0]:.1f} (unusual along the main modes)")
        if spe > lim[1]:
            reasons.append(f"SPE {spe:.0f} > {lim[1]:.0f} (shape outside the normal modes)")
        c.outlier = bool(reasons)
        c.outlier_reason = "; ".join(reasons)

    def components(self) -> dict[str, Any] | None:
        if len(self._lib) < self.min_lib:
            return None
        X = np.array(self._lib)
        mu = X.mean(axis=0)
        U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
        var = s ** 2
        K = min(self.K, Vt.shape[0])
        return {"mean": [_r(v, 2) for v in mu], "components": [[_r(v, 4) for v in Vt[k]] for k in range(K)],
                "explained": [_r(v, 4) for v in (var[:K] / var.sum())], "n_library": int(X.shape[0])}

    def summary(self, shield_ids: Sequence[str], last: int = 40) -> dict[str, Any]:
        cyc = self.cycles[-last:]
        types: dict[str, int] = {}
        for c in self.cycles:
            types[c.loading_type] = types.get(c.loading_type, 0) + 1
        return {
            "n_cycles": len(self.cycles),
            "n_outliers": int(sum(1 for c in self.cycles if c.outlier)),
            "loading_types": types,
            "recent": [c.to_dict(shield_ids) for c in reversed(cyc)],
            "recent_curves": [{"shield": shield_ids[c.shield], "index": c.index, "outlier": c.outlier,
                               "curve": [_r(v, 1) for v in c.curve]} for c in cyc[-12:]],
            "fpca": self.components(),
        }


# --------------------------------------------------------------------------- roof map
class RoofMap:
    def __init__(self, n_shields: int, cfg: dict):
        rc = cfg["research"]
        self.S = int(n_shields)
        self.web = float(cfg.get("strata", {}).get("web_m", 1.0))
        self.max_points = int(rc["roofmap_max_points"])
        self.lx, self.ls = (float(v) for v in rc["roofmap_length_m"])
        self.sf = float(rc["roofmap_signal_sd_bar"])
        self.sn = float(rc["roofmap_noise_sd_bar"])

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dx = (a[:, None, 0] - b[None, :, 0]) / self.lx
        ds = (a[:, None, 1] - b[None, :, 1]) / self.ls
        return self.sf ** 2 * np.exp(-0.5 * (dx * dx + ds * ds))

    def build(self, cycles: Sequence[Cycle], shield_ids: Sequence[str]) -> dict[str, Any]:
        pts = [(c.retreat_m, c.shield, c.twap) for c in cycles if math.isfinite(c.twap)]
        if len(pts) < 4:
            return {"available": False, "message": "Waiting for completed shield cycles (one per shield every "
                    "support cycle).", "n_cycles": len(pts)}
        pts = pts[-self.max_points:]
        P = np.array(pts, dtype=float)
        X = P[:, :2]
        y = P[:, 2]
        m = float(np.median(y))
        K = self._kernel(X, X) + self.sn ** 2 * np.eye(len(y))
        Lc = np.linalg.cholesky(K)
        alpha = np.linalg.solve(Lc.T, np.linalg.solve(Lc, y - m))
        x_lo, x_hi = float(X[:, 0].min()), float(X[:, 0].max())
        xs = np.arange(x_lo, x_hi + self.web * 0.5, self.web)
        gx, gs = np.meshgrid(xs, np.arange(self.S), indexing="ij")
        G = np.stack([gx.ravel(), gs.ravel()], axis=1)
        Ks = self._kernel(G, X)
        mean = m + Ks @ alpha
        v = np.linalg.solve(Lc, Ks.T)
        var = np.maximum(self.sf ** 2 - np.sum(v * v, axis=0), 0.0)
        mean = mean.reshape(len(xs), self.S)
        sd = np.sqrt(var).reshape(len(xs), self.S)
        weighting = periodic_weighting(xs, mean.mean(axis=1), self.web)
        return {
            "available": True,
            "retreat_m": [_r(v, 2) for v in xs],
            "shields": list(shield_ids),
            "mean_bar": [[_r(v, 1) for v in row] for row in mean],
            "sd_bar": [[_r(v, 2) for v in row] for row in sd],
            "points": [{"retreat_m": _r(a, 2), "shield": shield_ids[int(b)], "twap_bar": _r(c, 1)} for a, b, c in pts[-200:]],
            "face_profile_bar": [_r(v, 1) for v in mean.mean(axis=1)],
            "weighting": weighting,
            "kernel": {"type": "squared-exponential, separable", "length_retreat_m": self.lx,
                       "length_shields": self.ls, "signal_sd_bar": self.sf, "noise_sd_bar": self.sn,
                       "prior_mean_bar": _r(m, 1)},
            "n_cycles": len(pts),
        }


def periodic_weighting(x: np.ndarray, prof: np.ndarray, web: float) -> dict[str, Any]:
    """Peaks of the face-average roof-load profile and a forecast of the next weighting."""
    x = np.asarray(x, dtype=float)
    prof = np.asarray(prof, dtype=float)
    out: dict[str, Any] = {"peaks_m": [], "interval_m": None, "interval_sd_m": None, "next_m": None,
                           "next_sd_m": None, "period_m": None, "period_power": None, "status": "insufficient data"}
    if x.size < 6:
        return out
    base = float(np.median(prof))
    rsd = float(1.4826 * np.median(np.abs(prof - base))) + 1e-6
    thr = base + max(1.0 * rsd, 3.0)
    peaks = []
    for j in range(1, len(prof) - 1):
        if prof[j] >= prof[j - 1] and prof[j] > prof[j + 1] and prof[j] > thr:
            if not peaks or x[j] - peaks[-1][0] > 2.5 * web:
                peaks.append((float(x[j]), float(prof[j])))
            elif prof[j] > peaks[-1][1]:
                peaks[-1] = (float(x[j]), float(prof[j]))
    out["peaks_m"] = [{"retreat_m": _r(a, 2), "face_mean_bar": _r(b, 1)} for a, b in peaks]
    out["threshold_bar"] = _r(thr, 1)
    # least-squares periodogram over plausible weighting intervals
    span = x[-1] - x[0]
    if span >= 8 * web:
        periods = np.linspace(max(3 * web, 3.0), max(min(span, 40.0), 3 * web + 1), 120)
        y0 = prof - prof.mean()
        best, bp = None, -1.0
        for p in periods:
            A = np.stack([np.cos(2 * np.pi * x / p), np.sin(2 * np.pi * x / p)], axis=1)
            coef, *_ = np.linalg.lstsq(A, y0, rcond=None)
            power = float(1.0 - np.sum((y0 - A @ coef) ** 2) / max(np.sum(y0 ** 2), 1e-9))
            if power > bp:
                best, bp = float(p), power
        out["period_m"], out["period_power"] = _r(best, 2), _r(bp, 3)
    if len(peaks) >= 2:
        d = np.diff([p[0] for p in peaks])
        lam = float(d.mean())
        sd = float(d.std(ddof=1)) if d.size >= 2 else max(0.15 * lam, web)
        out.update({"interval_m": _r(lam, 2), "interval_sd_m": _r(sd, 2), "next_m": _r(peaks[-1][0] + lam, 2),
                    "next_sd_m": _r(sd, 2), "status": f"{len(peaks)} weightings observed"})
    elif len(peaks) == 1 and out["period_m"] and (out["period_power"] or 0) > 0.3:
        lam = float(out["period_m"])
        out.update({"interval_m": _r(lam, 2), "next_m": _r(peaks[0][0] + lam, 2), "next_sd_m": _r(0.25 * lam, 2),
                    "status": "1 weighting observed; interval from periodogram"})
    elif len(peaks) == 1:
        out["status"] = "1 weighting observed; need a second to estimate the interval"
    else:
        out["status"] = "no weighting above the robust threshold yet"
    return out


# --------------------------------------------------------------------------- time to yield
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)
_GH_W = _GH_W / _GH_W.sum()


def first_passage_prob(D: float, mu: float, sigma: float, h: float) -> float:
    """P(T_D <= h) for X_t = mu t + sigma W_t starting at 0, barrier D > 0 (inverse-Gaussian law):

        Phi((mu h - D) / (sigma sqrt h)) + exp(2 mu D / sigma^2) Phi((-D - mu h) / (sigma sqrt h)).
    """
    if D <= 0:
        return 1.0
    s = sigma * math.sqrt(h)
    a = log_ndtr((mu * h - D) / s)
    b = 2.0 * mu * D / (sigma * sigma) + log_ndtr((-D - mu * h) / s)
    return float(min(1.0, math.exp(a) + math.exp(min(b, 50.0))))


def time_to_yield(window: np.ndarray, loaded: np.ndarray, yield_bar: float, horizon_s: float,
                  sigma_floor: float, q_level: float, dt: float = 1.0) -> list[dict[str, Any] | None]:
    """Per channel: drift from a linear fit over the window, diffusion from the nominal level
    random walk (sqrt(q)), drift uncertainty integrated with Gauss-Hermite quadrature.

    ``window`` is (W, C) pressures (NaN = missing), ``loaded`` (W, C) bool. Channels not loaded
    throughout the window, or with under half valid samples, get None.
    """
    W, C = window.shape
    t = np.arange(W) * dt
    out: list[dict[str, Any] | None] = []
    sigma = max(math.sqrt(q_level), sigma_floor)
    for c in range(C):
        y = window[:, c]
        ok = np.isfinite(y) & loaded[:, c]
        if not loaded[:, c].all() or ok.sum() < max(10, W // 2):
            out.append(None)
            continue
        tt, yy = t[ok], y[ok]
        A = np.stack([np.ones_like(tt), tt - tt.mean()], axis=1)
        coef, res, *_ = np.linalg.lstsq(A, yy, rcond=None)
        resid = yy - A @ coef
        s2 = float(resid @ resid) / max(len(yy) - 2, 1)
        se = math.sqrt(s2 / max(float(np.sum((tt - tt.mean()) ** 2)), 1e-9))
        mu = float(coef[1])
        level = float(coef[0] + coef[1] * (tt[-1] - tt.mean()))
        D = yield_bar - level
        p = float(sum(w * first_passage_prob(D, mu + se * x, sigma, horizon_s) for x, w in zip(_GH_X, _GH_W)))
        eta = D / mu if mu > 1e-6 and D > 0 else None
        out.append({"p": p, "drift_bar_s": mu, "drift_se": se, "distance_bar": D, "level_bar": level,
                    "expected_s": eta})
    return out
