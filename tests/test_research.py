"""Tests for the research layer (mineshield.research), the analytics (mineshield.analytics) and
the digital-twin identifier (mineshield.calibrate)."""

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _engine_helpers import cfg as load_cfg  # noqa: E402

from mineshield.analytics import first_passage_prob, periodic_weighting  # noqa: E402
from mineshield.calibrate import identify, record_normal  # noqa: E402
from mineshield.engine import SimMeta  # noqa: E402
from mineshield.features import FeatureEngine  # noqa: E402
from mineshield.research import (  # noqa: E402
    SIGNATURES, ConformalFDR, LegKalmanBank, ResearchLayer, siegmund_arl0, siegmund_arl1, threshold_for_arl,
)
from mineshield.simulator import FaceSimulator  # noqa: E402
from mineshield.telemetry import TelemetryValidator, frame_to_readings, readings_to_vector  # noqa: E402


def _run(sim, cfg, n, layer=None, bank=None):
    """Feed n samples through validation + features into a research layer or a bare Kalman bank."""
    meta = SimMeta.from_sim(sim)
    val = TelemetryValidator(meta.channel_ids, cfg["limits"])
    fe = FeatureEngine(sim.n_shields, sim.legs_per_shield, cfg)
    out = []
    for _ in range(n):
        fr = sim.step()
        acc, _ = val.validate(frame_to_readings(fr, sim))
        v, _q = readings_to_vector(acc, meta.channel_ids)
        ff = fe.update(fr.t, v, fr.states, fr.time_in_state)
        if layer is not None:
            out.append(layer.update(ff))
        if bank is not None:
            bank.update(ff.t, ff.values, ff.states, ff.time_in_state)
            out.append(bank.z.copy())
    return out


# ------------------------------------------------------------------ sequential-test theory
def test_siegmund_arl_is_monotone_and_inverts():
    k = 0.5
    a = [siegmund_arl0(h, k) for h in (4, 8, 12, 16)]
    assert all(x < y for x, y in zip(a, a[1:]))
    assert siegmund_arl1(10, k, 2.0) < siegmund_arl1(10, k, 1.0) < siegmund_arl0(10, k)
    h = threshold_for_arl(1e6, k)
    assert siegmund_arl0(h, k) == pytest.approx(1e6, rel=1e-3)


def test_kalman_innovations_are_standardised_on_normal_data():
    c = load_cfg()
    sim = FaceSimulator(c, 2300)
    kb = LegKalmanBank(sim.n_shields, sim.legs_per_shield, c)
    zs = np.array(_run(sim, c, 1500, bank=kb)[300:])
    z = zs[np.isfinite(zs)]
    assert z.size > 10000
    assert abs(z.mean()) < 0.1
    assert 0.6 < z.std() < 1.2          # physics model + transient state explain normal operation


# ------------------------------------------------------------------ conformal FDR
def test_conformal_pvalues_are_valid_and_bh_controls_rejections():
    rng = np.random.default_rng(0)
    cal = rng.exponential(2.0, 20000)
    fdr = ConformalFDR(cal, alpha=0.05)
    s = rng.exponential(2.0, 5000)
    p = fdr.pvalues(s, np.ones(s.size, bool))
    # super-uniform under the null: P(p <= u) <= u (+ sampling slack)
    for u in (0.01, 0.05, 0.2):
        assert (p <= u).mean() <= u * 1.15 + 0.002
    # BH on 1000 null + 20 strong signals: signals found, few false discoveries
    s2 = np.concatenate([rng.exponential(2.0, 1000), np.full(20, 60.0)])
    act = np.ones(s2.size, bool)
    rej = fdr.bh(fdr.pvalues(s2, act), act)
    assert rej[-20:].all()
    assert rej[:-20].sum() <= 3
    # inactive channels are never rejected
    act[-1] = False
    assert not fdr.bh(fdr.pvalues(s2, act), act)[-1]


# ------------------------------------------------------------------ change detection + isolation
@pytest.fixture(scope="module")
def calib():
    from mineshield.research import load_or_compute_calibration
    return load_or_compute_calibration(load_cfg())


def test_leak_is_detected_with_change_point_and_isolated_to_one_leg(calib):
    c = load_cfg()
    sim = FaceSimulator(c, 2400)
    sim.inject("leakage", "S07", channel_id="S07-L2", magnitude=0.8, onset_t=1200.0, duration_s=240.0)   # S07 is loaded from t=1030 to 1500
    layer = ResearchLayer(SimMeta.from_sim(sim), c, calib)
    frames = _run(sim, c, 1400, layer=layer)
    ch = sim.channel_ids.index("S07-L2")
    hit = next((f for f in frames if f.t >= 1200 and f.fdr_reject[ch]), None)
    assert hit is not None and hit.t - 1200 < 120
    assert abs(hit.onset_neg[ch] - 1200) < 30          # change point near the true onset
    assert hit.shift_neg[ch] < 0
    iso = layer.fdi.isolate([6])
    assert iso is not None and iso["hypothesis"] == "leg_hydraulic_fault"
    # no other channel rejected by BH before the event
    assert not any(f.fdr_reject.any() for f in frames if f.t < 1195)


def test_signature_matrix_hypotheses_are_distinguishable():
    sig = {k: np.array(v) for k, v in SIGNATURES.items()}
    names = list(sig)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = (sig[a] >= 0) & (sig[b] >= 0)
            assert (sig[a][both] != sig[b][both]).any(), (a, b)


# ------------------------------------------------------------------ analytics
def test_first_passage_matches_reflection_principle_without_drift():
    D, s, h = 40.0, 1.0, 600.0
    assert first_passage_prob(D, 0.0, s, h) == pytest.approx(2 * norm.sf(D / (s * math.sqrt(h))), rel=1e-6)
    assert first_passage_prob(D, 0.2, s, h) > first_passage_prob(D, 0.0, s, h) > first_passage_prob(D, -0.2, s, h)
    assert first_passage_prob(0.0, 0.0, s, h) == pytest.approx(1.0)


def test_periodic_weighting_recovers_interval_and_forecasts_next():
    x = np.arange(0, 40.0, 0.25)
    centres = [6.0, 16.0, 26.0, 36.0]
    prof = 300 + sum(25 * np.exp(-0.5 * ((x - c) / 1.2) ** 2) for c in centres)
    w = periodic_weighting(x, prof, 1.0)
    assert len(w["peaks_m"]) == 4
    assert w["interval_m"] == pytest.approx(10.0, abs=0.5)
    assert w["next_m"] == pytest.approx(46.0, abs=1.0)


# ------------------------------------------------------------------ digital-twin identification
@pytest.mark.parametrize("tau_true", [45.0, 80.0])
def test_identify_recovers_setting_time_constant_and_noise(tau_true):
    c = load_cfg()
    c2 = copy.deepcopy(c)
    c2["simulator"]["tau_load_s"] = tau_true
    V, ST, TI, L = record_normal(c2, 7300, 1800.0, {"noise_bar": 3.0})
    est = identify(V, ST, TI, c, L)
    assert est["tau_load_s"] == pytest.approx(tau_true, rel=0.03)
    assert est["noise_bar"] == pytest.approx(3.0, rel=0.05)
