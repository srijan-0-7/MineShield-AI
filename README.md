<div align="center">

# 🛡️ MineShield AI
### Intelligent IoT Monitoring & Explainable Anomaly Detection for Longwall Roof Support Shields

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Tests Passing](https://img.shields.io/badge/Tests-204%20Passed-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](tests)
[![Evaluation F1](https://img.shields.io/badge/Benchmark%20F1-0.968-blueviolet?style=for-the-badge)](data/eval_results.json)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype%20(MVP)-orange?style=for-the-badge)](#disclaimer)

<p align="center">
  <b>A hybrid, physics-grounded AI surveillance system designed to safeguard underground coal mining operations.</b><br>
  Detects roof weighting, hydraulic failures, and sensor dropouts in real-time with explainable, evidence-backed root cause analysis.
</p>

[Key Features](#-key-features) •
[Research Layer](#-research-layer-mineshield-v02) •
[Architecture](#-system-architecture) •
[Benchmark Evaluation](#-benchmark-results) •
[Quick Start](#-quick-start) •
[Free Hosting](#-free-hosting-hugging-face-static-space) •
[Demo Guide](#-interactive-demo-guide) •
[Project Structure](#-project-structure)

</div>

---

> [!WARNING]
> **Safety & Research Disclaimer:**  
> This prototype uses simulated telemetry and simplified engineering models ($F = P \times A$). It is an academic/engineering research prototype and **not a certified mining safety system**. It does not establish the absolute probability of roof collapse and must **not** be used to authorize live mining operations or replace certified intrinsically safe equipment (DGMS / IECEx) and standard approved procedures.

---

## 📌 Overview & Motivation

Longwall coal mining relies heavily on massive hydraulic shield supports to hold the strata while shearers extract coal. Shield failure or unpredicted roof-weighting events can trigger catastrophic cave-ins, equipment burial, and severe hazards.

Traditional monitoring relies on simplistic fixed-pressure thresholds (e.g., alert if $P > 380 \text{ bar}$) or rolling statistical deviations. These approaches suffer from:
1. **High false alarm rates** caused by ordinary shield advance and setting cycles.
2. **Blind spots** to slow leakages, canopy leg imbalances, and severe sensor/gateway malfunctions.
3. **No explainability** or root-cause disambiguation between geological pressure changes and physical sensor faults.

**MineShield AI** solves this through a **three-tier hybrid detection engine**:
* **Layer 1: Domain-Engineered Rules** — Phase-aware checks (advance, setting, loaded) that suppress alerts during standard shield moves.
* **Layer 2: Calibrated Machine Learning (Isolation Forest)** — Unsupervised anomaly scoring trained exclusively on normal operating cycles.
* **Layer 3: Sensor-vs-Process Correlator** — Distinguishes genuine strata pressure changes from sensor freezes, drops, or telemetry disconnects, producing human-readable causal explanations.

**Version 0.2** adds a statistical research layer, **MineShield+**, which is now the live detector: a physics-informed Kalman filter and CUSUM per leg, face-wide false-discovery control, leak and yield-risk estimates, fault isolation and ground-control analytics (see [Research Layer](#-research-layer-mineshield-v02)).

---

## ⚡ Key Features

- **🏎️ Sub-Second Ingestion & Real-Time Monitoring:** Handles multi-channel telemetry ($12\text{ shields} \times 2\text{ to }4\text{ hydraulic legs}$) with strict schema validation.
- **🧠 Hybrid AI + Domain Detection:** Combines physical boundary rules with a calibrated Isolation Forest model (calibrated so $1.0 = \text{threshold}$).
- **🔍 Explainable AI (XAI) with Evidence Tracing:** Every alert is accompanied by raw sensor values, fired rules, feature contributions, and neighbouring shield comparisons.
- **🛡️ Sensor-Fault Disambiguation:** Hardware failures (stuck sensors, electrical spikes, packet dropouts) are flagged as maintenance items rather than false roof-weighting crises.
- **🎮 Interactive Simulation & Fault Injection:** Built-in engine to inject 9 distinct fault scenarios into the live stream on demand.
- **🔬 MineShield+ Research Layer (v0.2):** Kalman–CUSUM change detection with change-point estimates, conformal p-values with Benjamini–Hochberg FDR control, fault isolation, leak coefficient and time-to-yield risk per leg.
- **🗺️ Ground-Control Analytics:** Support-cycle FPCA, a Gaussian-process roof-load map, periodic-weighting detection and forecast, and digital-twin recalibration from site telemetry.
- **🎞️ Real-Time Face Animation:** Supports advance behind the shearer with legs coloured by pressure, plus a side section of the selected support.
- **🌐 Free In-Browser Deployment:** The whole Python backend also runs inside the browser with Pyodide, so the app can be hosted free as a Hugging Face Static Space.
- **📊 Zero-Dependency Vanilla Dashboard:** Lightweight, responsive web interface built with vanilla JavaScript and hand-crafted SVG charts (no bulky frontend node dependencies).
- **🧪 100% Offline & Fully Reproducible:** Runs with deterministic random seeds and zero cloud or paid API requirements.

---

## 🔬 Research Layer (MineShield+, v0.2)

| Component | Mathematics | Where |
|:---|:---|:---|
| Leg state estimator | 2-state Kalman filter. y = P_set·e(τ) + (ℓ + T)(1 − e(τ)), with ℓ a random-walk level and T an AR(1) transient. Noise scale estimated online from second differences. | `research.LegKalmanBank` |
| Change detection | Robust two-sided CUSUM on clipped standardised innovations. Change point taken as the last zero of the statistic. Restart after alarm. | `research.LegKalmanBank` |
| Threshold design | Siegmund ARL₀/ARL₁ approximations, plus an empirical up-crossing calibration on normal seeds 2200–2203 | `research.compute_calibration` |
| Face-wide error control | Conformal p-values with an exponential tail beyond the 99 % quantile, then Benjamini–Hochberg at α = 5·10⁻⁴ across channels | `research.ConformalFDR` |
| Leg health | Leak coefficient k = −(b_obs − b_model)/P̄ from an exponentially weighted regression | `research.LeakEstimator` |
| Yield risk | Inverse-Gaussian first-passage probability, integrated over the drift uncertainty by Gauss–Hermite quadrature | `analytics.time_to_yield` |
| Fault isolation | 9 binary parity residuals matched against 7 hypotheses, with evidence forgetting over 60 s | `research.FaultIsolator` |
| Cycle analytics | Setting pressure, final pressure, TWAP and loading type per cycle. FPCA with T²/SPE and robust log-scale limits flags abnormal cycle shapes. | `analytics.CycleAnalyzer` |
| Roof-load map | GP kriging of cycle TWAP over (retreat, shield) with a separable squared-exponential kernel, and a posterior sd | `analytics.RoofMap` |
| Periodic weighting | Profile peaks, a least-squares periodogram, and a forecast of the next weighting position | `analytics.periodic_weighting` |
| Digital-twin recalibration | Profile least squares for the setting-curve constant τ_load and MAD of second differences for the noise. The CUSUM threshold is then re-derived on the recalibrated simulator. | `calibrate` |

MineShield+ combines the hybrid rules and Isolation Forest with FDR-gated CUSUM triggers (`cusum_rise`, `cusum_drop`), an isolation-aware correlator (it does not merge neighbouring supports into an alert isolated to one leg circuit), and a research snapshot on every alert: hypothesis, change point, p-value and leak.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph S["1. Physics & Telemetry Layer"]
        A["FaceSimulator<br/>(Roof load + Advance/Setting cycle + Hydraulic lag + Noise)"] -->|Simulated Readings| B["TelemetryValidator & DeviceMonitor<br/>(Range, schema, stale timestamps, gateway health)"]
    end

    subgraph F["2. Feature & Signal Extraction"]
        B --> C["FeatureEngine<br/>(Baseline deviation, 5s/30s gradients, leg imbalance, neighbour variance, missing fraction)"]
    end

    subgraph D["3. Hybrid Detection Engine"]
        C --> D1["RuleEngine<br/>(High/low limits, rapid rates, phase suppression, sensor stuck)"]
        C --> D2["Isolation Forest (AI)<br/>(Normal-only training, score calibrated to 1.0)"]
    end

    subgraph C2["4. Correlation & Explainability"]
        C --> D3["MineShield+ research layer<br/>(Kalman–CUSUM, conformal FDR, fault isolation, leak & yield risk)"]
        D3 --> E
        D1 --> E["AlertCorrelator & Explainer<br/>(Sensor-first suppression, multi-shield merging, 0-100 priority, root-cause trace)"]
        D2 --> E
    end

    subgraph U["5. Presentation & API"]
        E --> G["FastAPI Backend (/api/...)"]
        G --> H["Vanilla JS Dashboard<br/>(Live face map, leg timeseries, heatmap, drill-down drawer)"]
    end
```

---

## 🏆 Benchmark Results

MineShield was evaluated on a strictly held-out synthetic test suite (**16 episodes of 30 minutes, 48 injected events, seeds 3000–3015**, completely isolated from training and tuning seeds):

| Method | Precision | Recall | F1 Score | False Alerts / hr | Median Delay |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Fixed Threshold** ($380 / 150 \text{ bar}$) | 100.0% | 25.0% | 0.400 | **0.00** | 54 s |
| **Rolling MAD** (Robust $z > 6$) | 100.0% | 27.1% | 0.426 | **0.00** | 122 s |
| **Isolation Forest Only** | 91.9% | 50.0% | 0.648 | 0.38 | 34 s |
| **MineShield Hybrid (Rules + AI)** | 91.5% | 100.0% | 0.956 | 0.62 | 4 s |
| **Kalman–CUSUM Only** (fixed $h$) | 96.1% | 64.6% | 0.772 | 0.25 | 21 s |
| 🛡️ **MineShield+ (Hybrid + FDR-gated CUSUM)** | **93.8%** | **100.0%** | **0.968** | **0.50** | **4 s** |

### Key Diagnostic Insights:
* **100% Event-Level Recall:** Both the hybrid and MineShield+ catch all 48 benchmark events.
* **100% Category Classification Accuracy:** Perfect disambiguation across all events ($28/28$ Process, $15/15$ Sensor, $5/5$ Telemetry).
* **Faster on slow faults:** MineShield+ detects gradual rises in 61 s (hybrid 102 s) and leg imbalances in 50 s (hybrid 114 s); leakage 20 s (hybrid 23 s).
* **Fault isolation:** 46/48 detected events are isolated to a hypothesis consistent with the injected fault (multi-shield loading is weakest, 3/5).

### Robustness Under Simulator Shift
4 episodes per variant; F1 / false alerts per hour:

| Variant | Hybrid | Kalman–CUSUM | MineShield+ |
|:---|:---:|:---:|:---:|
| Nominal | 0.91 / 1.5 | 0.75 / 1.0 | 0.91 / 1.5 |
| Slower load build-up (τ 70 s instead of 45 s) | 0.91 / 1.5 | 0.43 / 12.5 | 0.45 / 15.0 |
| ↳ twin recalibrated from 1 h of normal telemetry (τ̂ = 70.1 s) | 0.91 / 1.5 | 0.82 / 0.5 | **0.93 / 1.0** |
| Noisier sensors (5 bar) | 0.46 / 16.0 | 0.78 / 0.5 | 0.46 / 16.0 |
| ↳ twin recalibrated (noise 5.02 bar, h 27.3) | 0.46 / 16.0 | 0.80 / 0.0 | 0.44 / 16.0 |
| Stronger normal transients | 0.42 / 19.0 | 0.27 / 26.5 | 0.36 / 26.0 |
| Periodic weighting 30 bar | 0.83 / 3.0 | 0.80 / 1.0 | 0.85 / 3.0 |
| Rising roof load (+60 bar/h) | 0.82 / 3.0 | 0.82 / 0.5 | 0.82 / 3.0 |

**Face scaling:** with normal operation only, the Kalman–CUSUM bank raises 0 false alerts/h at 12, 24, 48 and 96 shields; the hybrid and MineShield+ rise to 3/h at 48–96 shields (from the per-channel Isolation Forest path).

**Where it is weaker:** noisier sensors break the rules and Isolation Forest path; recalibrating the twin fixes the CUSUM path but not the fixed-bar thresholds. Stronger normal transients hurt every method. All numbers come from this project's own simulator, so real-data performance is unknown, and each event type appears only 5–6 times.

---

## 🕹️ Supported Injected Fault Scenarios

The simulator provides 9 built-in fault profiles to stress-test detection pipelines:

| Category | Event Type | Description | System Response |
|:---|:---|:---|:---|
| **Process** | `gradual_rise` | Progressive roof pressure loading | Persistent deviation alert |
| **Process** | `pressure_spike` | Sudden strata impulse | Rapid rise rate limit trigger |
| **Process** | `leakage` | Hydraulic leg fluid decay | Leg-imbalance & negative gradient detection |
| **Process** | `leg_imbalance` | Unequal roof load distribution | Inter-leg delta threshold alert |
| **Process** | `multi_shield_loading` | Wide-area weighting across neighbouring shields | Multi-shield correlation alert |
| **Sensor** | `sensor_spike` | Electrical/transient single-step spike | Sensor anomaly flag (process rules suppressed) |
| **Sensor** | `sensor_stuck` | Sensor line freezes at constant value | Sensor zero-variance flag |
| **Sensor** | `sensor_dropout` | Missing telemetry packets | Data quality penalty & dropout alert |
| **Telemetry**| `telemetry_interruption`| Complete gateway communications failure | Gateway offline warning, state marked unobserved |

---

## 🚀 Quick Start

### Prerequisites
* **Python 3.11+** (Tested on Python 3.12 and 3.13)
* No external databases or node.js build tools required.

### 1. Clone & Set Up

```bash
git clone https://github.com/srijan-0-7/MineShield-AI.git
cd MineShield-AI
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Server

```bash
python run.py
```
> *On the very first launch, the anomaly model trains on synthetic normal-only data in ~20 seconds and caches to `data/model.pkl`. The research calibration (CUSUM threshold and conformal sample, from 4 h of normal simulated operation) is computed once in ~30–60 seconds and cached to `data/research_calibration.json`.*

Open your browser at **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (or run with `--port 8001` if port 8000 is occupied).

---

## 🌐 Free Hosting (Hugging Face Static Space)

The same app runs without any server: `frontend/pyworker.js` loads the Python package into the visitor's browser with [Pyodide](https://pyodide.org), and `mineshield/webapi.py` answers the `/api` calls there (same contract, no FastAPI). The page picks this mode automatically when no server answers `/api`, and falls back across CDN mirrors if one is blocked. Re-running the evaluation is disabled in this mode; the saved results are shown.

```bash
npm install --no-save --no-package-lock pyodide@314.0.8
node deploy/static_space/train_in_pyodide.mjs static_space_build   # model pickled by Pyodide's scikit-learn
python deploy/static_space/build.py static_space_build
```

Create a Space with the **Static** SDK and upload the *contents* of `static_space_build/`. The first visit downloads about 30 MB and starts in 20–40 seconds.

---

## 🧪 Testing & Verification

MineShield includes an extensive automated verification suite:

```bash
# 1. Run all 204 unit and integration tests (a few minutes)
python -m pytest tests -q

# 2. Run the held-out benchmark evaluation: 6 methods, simulator-shift and face-scaling studies (~5min)
#    add --no-shift --no-scaling for a quicker run
python -m mineshield.evaluation

# 3. Repeat the AI threshold and persistence parameter sweep (~5min)
python -m mineshield.tuning

# 4. Digital-twin parameter-recovery check
python -m mineshield.calibrate
```

---

## 🎯 Interactive Demo Guide

1. **Start the simulation:** Open the dashboard, set simulation speed to **`20x`**, and click **Start**.
2. **Observe normal cycle:** Notice shields transitioning between *advancing* (grey bar), *setting* (~250 bar), and *loaded* (~320 bar).
3. **Inject a Hydraulic Leak:**
   - Go to **Inject event** $\rightarrow$ select *Leakage-like pressure drop* on `S07`, leg `L2`.
   - Within ~20s, `S07` highlights in red, and an alert is generated.
4. **Inspect the Explainability Drawer:**
   - Click the alert card. Notice the detailed trace: observed values vs. thresholds, AI score, leg imbalance percentage, and verification checklist.
   - Click **"Reveal ground truth"** to confirm the diagnosis against the injected event.
5. **Inject a Sensor Fault:**
   - Select *Sensor stuck at constant value* on `S03`.
   - Observe that the alert is categorized as **Sensor (purple)** rather than a false roof-collapse emergency.
6. **Explore the research layer (v0.2):**
   - The alert drawer's research card shows the isolated hypothesis (e.g. *Leg hydraulic fault*), CUSUM change point, FDR p-value and leak coefficient.
   - Set **Periodic weighting** to 30 bar, press **Reset**, run at **120x**, then open **Research analytics** for the roof-load map, weighting forecast, cycle FPCA and the fault-signature matrix.

---

## 📂 Project Structure

```
MineShield-AI/
├── config/
│   └── default.json          # Engineering thresholds, physical parameters, simulator bounds
├── data/
│   ├── eval_results.json     # Held-out benchmark metrics and confusion data
│   ├── model.pkl             # Cached Isolation Forest anomaly model
│   └── tuning_results.txt    # Grid sweep results on tuning seeds
├── deploy/static_space/      # Build script for the free in-browser Hugging Face Static Space
├── docs/
│   ├── API_CONTRACT.md       # REST API endpoint schema and specifications
│   ├── DEMO_SCRIPT.md        # Step-by-step 3-5 minute live demonstration script
│   └── MODEL_SPEC.md         # Equations, feature definitions, and evaluation protocol
├── frontend/                 # Zero-build vanilla web interface
│   ├── index.html            # Main dashboard markup
│   ├── styles.css            # Responsive dark/industrial styling
│   ├── app.js                # UI state management and polling loops
│   ├── charts.js             # High-performance hand-written SVG charting
│   ├── facesim.js            # Real-time animated longwall face and support section
│   ├── pyworker.js           # Pyodide web worker: runs the Python backend in the browser
│   └── api.js                # Backend client (server or in-browser, auto-detected)
├── mineshield/               # Core Python package
│   ├── alerts.py             # Alert correlation, priority ranking, and explainability
│   ├── analytics.py          # Cycle FPCA, GP roof map, periodic weighting, time-to-yield
│   ├── api.py                # FastAPI endpoints and static file mounts
│   ├── calibrate.py          # Digital-twin recalibration from site telemetry
│   ├── config.py             # Configuration loader
│   ├── engine.py             # Core real-time coordinator
│   ├── evaluation.py         # Evaluation benchmark suite
│   ├── features.py           # Feature engineering and rolling statistics
│   ├── model.py              # Calibrated Isolation Forest anomaly detector
│   ├── physics.py            # Shield force calculations (F = P x A)
│   ├── research.py           # Kalman–CUSUM, conformal FDR, leak estimator, fault isolation
│   ├── rules.py              # Domain engineering rules
│   ├── simulator.py          # Longwall face synthetic data generator
│   ├── telemetry.py          # Ingestion validation and gateway monitoring
│   ├── tuning.py             # Anomaly threshold optimization
│   └── webapi.py             # FastAPI-free API dispatcher for the in-browser build
├── tests/                    # 204 unit and integration tests
├── requirements.txt          # Minimal production dependencies
├── run.py                    # Server launcher
└── README.md
```

---

## 📐 Engineering Physics & Parameters

* **Force Equation:** $F = P \times A$
* **Bore Diameter:** $0.32 \text{ m} \implies \text{Piston Area } A = 0.0804 \text{ m}^2$
* **Nominal Loading:** $300 \text{ bar} \approx 2.41 \text{ MN}$ per leg.
* **Operating Limits:**
  * Setting Pressure: $250 \text{ bar}$
  * High Pressure Warning: $380 \text{ bar}$
  * Yield Valve Cap: $420 \text{ bar}$
  * Low Pressure Boundary: $150 \text{ bar}$
  * Sensor Range: $0 - 600 \text{ bar}$

---

## 🧭 Implemented vs. Deferred

**Deferred:** MQTT or physical-sensor adapters; productivity and downtime analysis; recalibrating the rules and Isolation Forest path from site data; a time-series foundation-model baseline (it would need PyTorch and model downloads, which conflicts with the offline design).

**Before any real deployment**, all of the following are needed and none has been done: certified (Ex / IECEx / DGMS-approved) hardware, calibration against real mine data, mine-specific threshold validation, and a safety assessment.

---

## 📄 License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
