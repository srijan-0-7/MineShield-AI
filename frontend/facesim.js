// Real-time longwall face animation (Canvas 2D, no libraries).
//
// Everything drawn comes from the live State: shield operating states and time in state, leg
// pressures and quality, alerts, retreat geometry and the research layer. Between two polls the
// renderer interpolates sim time, cycle phase and pressures, so the face moves smoothly at the
// display frame rate while staying anchored to the backend's samples.
//
//  * FaceView    - plan view of the panel: coal ahead, the shearer cutting along the armoured face
//                  conveyor (AFC), supports advancing one web at a time, legs coloured by pressure,
//                  the goaf caving behind, alert rings and the forecast weighting line.
//  * SectionView - side elevation of the selected support: roof strata, load arrows, legs that
//                  retract and re-set through the cycle, and one pressure gauge per leg.

import { colorFor, PRESSURE_SCALE, fmtT } from './charts.js';

const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)');
const TAU = Math.PI * 2;
const lerp = (a, b, w) => a + (b - a) * w;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const mod = (a, n) => ((a % n) + n) % n;
const CAT_COLOR = { process: '#E5484D', sensor: '#4C9AFF', telemetry: '#8B98A8' };

function rng(seed) {            // small deterministic PRNG for textures (mulberry32)
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fitCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ------------------------------------------------------------------ shared timeline
export class Timeline {
  constructor() {
    this.prev = null;
    this.cur = null;
    this.arrive = 0;
    this.span = 500;
    this.running = false;
  }

  push(state, running, pollMs) {
    if (this.cur && state.sim.t < this.cur.t) this.prev = null;   // reset happened
    const snap = Timeline.snapshot(state);
    if (this.cur && snap.t === this.cur.t && snap.n === this.cur.n) {
      this.cur = snap;                                              // same sample (re-fetch): refresh fields
      this.running = running;
      return;
    }
    this.prev = this.cur && this.cur.n === snap.n ? this.cur : null;
    this.cur = snap;
    this.arrive = performance.now();
    this.span = Math.max(120, pollMs || 500);
    this.running = running;
  }

  static snapshot(st) {
    const g = st.geometry || {};
    const cyc = g.cycle_s || 600, adv = g.advance_s || 10, set = g.setting_s || 120;
    const shields = st.shields.map((s, i) => {
      const base = s.state === 'advancing' ? 0 : s.state === 'setting' ? adv : adv + set;
      return {
        id: s.id, state: s.state, phase: base + s.time_in_state_s, status: s.status,
        legs: s.legs.map((l) => ({ v: l.value, q: l.quality, ch: l.channel })),
        mean: s.mean_bar, retreat: g.retreat_m ? g.retreat_m[i] : 0,
      };
    });
    const alerts = new Map();
    st.alerts.filter((a) => a.active).forEach((a) => a.shields.forEach((sid) => {
      const prev = alerts.get(sid);
      if (!prev || a.priority > prev.priority) alerts.set(sid, a);
    }));
    return {
      t: st.sim.t, n: st.shields.length, legs: st.sim.legs_per_shield, shields, alerts, geometry: g,
      cyc, adv, set, research: st.research || null,
    };
  }

  // Interpolated view at the current frame.
  view(now = performance.now()) {
    const cur = this.cur;
    if (!cur) return null;
    const prev = this.prev;
    let w = 1;
    if (prev && this.running && !REDUCED.matches) w = clamp((now - this.arrive) / this.span, 0, 1);
    const t = prev ? lerp(prev.t, cur.t, w) : cur.t;
    const back = cur.t - t;              // seconds behind the newest sample
    const shields = cur.shields.map((s, i) => {
      const p = prev ? prev.shields[i] : null;
      const phase = mod(s.phase - back, cur.cyc);
      const st = phase < cur.adv ? 'advancing' : phase < cur.adv + cur.set ? 'setting' : 'loaded';
      const legs = s.legs.map((l, j) => {
        const lp = p ? p.legs[j] : null;
        const v = l.v == null ? null : lp && lp.v != null ? lerp(lp.v, l.v, w) : l.v;
        return { v, q: l.q, ch: l.ch };
      });
      // retreat: the server value counts started advances; slide during the advance itself
      let retreat = s.retreat;
      const web = cur.geometry.web_m || 1;
      if (st === 'advancing') retreat = retreat - web + web * clamp(phase / cur.adv, 0, 1);
      else if (s.state === 'advancing' && st !== 'advancing') retreat = s.retreat;
      return { ...s, phase, st, legs, retreat };
    });
    return { t, shields, cur, w };
  }
}

// ------------------------------------------------------------------ plan view
export class FaceView {
  constructor(canvas, timeline, opts = {}) {
    this.cv = canvas;
    this.tl = timeline;
    this.onSelect = opts.onSelect || (() => {});
    this.selected = 'S01';
    this.forecast = null;      // {next_m, next_sd_m}
    this.hits = [];
    this.drum = 0;
    this.chain = 0;
    this.last = performance.now();
    this.rubble = [];
    this.hover = null;
    canvas.addEventListener('click', (e) => {
      const h = this.hit(e);
      if (h) this.onSelect(h);
    });
    canvas.addEventListener('mousemove', (e) => {
      const h = this.hit(e);
      this.hover = h;
      canvas.style.cursor = h ? 'pointer' : 'default';
    });
    canvas.addEventListener('mouseleave', () => { this.hover = null; });
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  hit(e) {
    const r = this.cv.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const h = this.hits.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
    return h ? h.id : null;
  }

  loop(now) {
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    if (this.tl.running && !REDUCED.matches) {
      this.drum += dt * 7;
      this.chain += dt * 46;
    }
    if (this.cv.isConnected && this.cv.offsetParent !== null) this.draw(now);
    requestAnimationFrame(this.loop);
  }

  draw(now) {
    const v = this.tl.view(now);
    const { ctx, w, h } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, w, h);
    if (!v) {
      ctx.fillStyle = '#5D6B7B';
      ctx.font = '13px system-ui';
      ctx.fillText('Waiting for the first sample…', 20, 30);
      return;
    }
    const { cur } = v;
    const S = cur.n, L = cur.legs;
    const padX = 54, top = 34, bottom = 30;
    const fw = w - 2 * padX;
    const sw = fw / S;                               // width of one support
    const web = cur.geometry.web_m || 1;
    // vertical scale: metres of retreat to pixels; the camera keeps the face line at ~42 % height
    const ppm = clamp(h / 14, 18, 44);
    const meanRetreat = v.shields.reduce((a, s) => a + s.retreat, 0) / S;
    const faceY = top + (h - top - bottom) * 0.40;
    const Y = (m) => faceY - (m - meanRetreat) * ppm;          // retreat grows upwards
    const shieldLen = 3.2 * ppm;                                // canopy length along the retreat

    // --- coal ahead of the face: dark seam with cleat lines that scroll with the retreat
    const g = ctx.createLinearGradient(0, 0, 0, faceY);
    g.addColorStop(0, '#11161D');
    g.addColorStop(1, '#1C232D');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    ctx.save();
    ctx.globalAlpha = 0.7;
    ctx.strokeStyle = '#262F3B';
    ctx.lineWidth = 1;
    const cleat = 0.9 * ppm, off = mod(meanRetreat * ppm, cleat);
    for (let y = faceY - off - cleat; y > -cleat; y -= cleat) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y + 6);
      ctx.stroke();
    }
    ctx.restore();

    // forecast weighting (from the roof-load map) as a band ahead of the face
    if (this.forecast && this.forecast.next_m != null) {
      const yN = Y(this.forecast.next_m), sd = (this.forecast.next_sd_m || 1) * ppm;
      if (yN > -sd && yN < h + sd) {
        const gg = ctx.createLinearGradient(0, yN - sd, 0, yN + sd);
        gg.addColorStop(0, 'rgba(227,179,65,0)');
        gg.addColorStop(0.5, 'rgba(227,179,65,0.16)');
        gg.addColorStop(1, 'rgba(227,179,65,0)');
        ctx.fillStyle = gg;
        ctx.fillRect(padX, yN - sd, fw, 2 * sd);
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = 'rgba(227,179,65,0.85)';
        ctx.beginPath();
        ctx.moveTo(padX, yN);
        ctx.lineTo(padX + fw, yN);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#E3B341';
        ctx.font = '600 11px system-ui';
        ctx.fillText(`Forecast weighting · ${this.forecast.next_m.toFixed(1)} m ± ${(this.forecast.next_sd_m || 0).toFixed(1)}`, padX + 6, yN - 6);
      }
    }

    // --- shearer position: the support advancing now trails the shearer by ~2.5 supports
    const advPhase = v.shields.map((s) => s.phase);
    let lead = 0;
    // index of the shield with the smallest phase (most recently started its cycle)
    let iMin = 0;
    advPhase.forEach((p, i) => { if (p < advPhase[iMin]) iMin = i; });
    lead = iMin + clamp(advPhase[iMin] / (cur.cyc / S), 0, 1);
    const shearX = padX + mod(lead + 2.5, S) * sw;

    // cut coal face: behind the shearer the face has moved one web; ahead of it, not yet.
    // The roadway between the face and the supports is open (dark); the face edge is lit.
    const faceAt = (i) => {
      const x = padX + (i + 0.5) * sw;
      return Y(meanRetreat + 0.75 + (x < shearX ? web : 0));
    };
    ctx.fillStyle = '#090C10';
    ctx.beginPath();
    ctx.moveTo(0, h);
    ctx.lineTo(0, faceAt(0));
    for (let i = 0; i < S; i++) {
      ctx.lineTo(padX + i * sw, faceAt(i));
      ctx.lineTo(padX + (i + 1) * sw, faceAt(i));
    }
    ctx.lineTo(w, faceAt(S - 1));
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = '#56657A';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, faceAt(0));
    for (let i = 0; i < S; i++) {
      ctx.lineTo(padX + i * sw, faceAt(i));
      ctx.lineTo(padX + (i + 1) * sw, faceAt(i));
    }
    ctx.lineTo(w, faceAt(S - 1));
    ctx.stroke();

    // --- AFC (conveyor) band along the face, with moving flights
    const afcY = Y(meanRetreat + 0.35) - 5;
    ctx.fillStyle = '#1B2330';
    ctx.fillRect(padX - 18, afcY, fw + 36, 10);
    ctx.strokeStyle = '#3A4757';
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 9]);
    ctx.lineDashOffset = -this.chain;
    ctx.beginPath();
    ctx.moveTo(padX - 18, afcY + 5);
    ctx.lineTo(padX + fw + 18, afcY + 5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.lineDashOffset = 0;

    // --- shearer with two rotating drums
    ctx.save();
    ctx.translate(shearX, afcY + 5);
    ctx.fillStyle = '#C9A227';
    ctx.strokeStyle = '#0B0F14';
    ctx.lineWidth = 1.5;
    const bodyW = Math.max(34, sw * 1.6);
    ctx.beginPath();
    ctx.roundRect(-bodyW / 2, -9, bodyW, 18, 4);
    ctx.fill();
    ctx.stroke();
    [-1, 1].forEach((side) => {
      const dx = side * (bodyW / 2 + 9);
      ctx.save();
      ctx.translate(dx, -10);
      ctx.rotate(this.drum * side);
      ctx.fillStyle = '#8A949F';
      ctx.beginPath();
      ctx.arc(0, 0, 10, 0, TAU);
      ctx.fill();
      ctx.strokeStyle = '#E3B341';
      ctx.lineWidth = 2;
      for (let k = 0; k < 6; k++) {
        const a = (k / 6) * TAU;
        ctx.beginPath();
        ctx.moveTo(Math.cos(a) * 4, Math.sin(a) * 4);
        ctx.lineTo(Math.cos(a + 0.6) * 11, Math.sin(a + 0.6) * 11);
        ctx.stroke();
      }
      ctx.restore();
    });
    ctx.fillStyle = '#0B0F14';
    ctx.font = '700 9px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('SHEARER', 0, 3);
    ctx.restore();
    // coal dust when running
    if (this.tl.running && !REDUCED.matches) {
      ctx.save();
      const r = rng(Math.floor(now / 60));
      for (let k = 0; k < 14; k++) {
        ctx.fillStyle = `rgba(160,170,180,${0.05 + r() * 0.12})`;
        ctx.beginPath();
        ctx.arc(shearX + (r() - 0.5) * bodyW * 1.8, afcY - 14 - r() * 18, 1 + r() * 2.5, 0, TAU);
        ctx.fill();
      }
      ctx.restore();
    }

    // --- goaf behind the supports: caved rubble that follows the retreat
    const goafTop = Y(meanRetreat - 0.3) + shieldLen;
    const gg2 = ctx.createLinearGradient(0, goafTop, 0, h);
    gg2.addColorStop(0, '#1A1F27');
    gg2.addColorStop(1, '#0E1218');
    ctx.fillStyle = gg2;
    ctx.fillRect(0, goafTop, w, h - goafTop);
    const rr = rng(1234);
    const rubStep = 0.7 * ppm;
    const base = Math.floor(meanRetreat * ppm / rubStep);
    for (let row = -2; row < (h - goafTop) / rubStep + 2; row++) {
      const rowSeed = rng(base - row + 99991);
      const yRow = goafTop + row * rubStep + mod(meanRetreat * ppm, rubStep);
      for (let k = 0; k < Math.ceil(w / 26); k++) {
        const x = k * 26 + rowSeed() * 20;
        const s = 3 + rowSeed() * 8;
        ctx.fillStyle = `rgba(${70 + rowSeed() * 40},${76 + rowSeed() * 40},${86 + rowSeed() * 40},${0.10 + rowSeed() * 0.2})`;
        ctx.beginPath();
        ctx.moveTo(x, yRow);
        ctx.lineTo(x + s, yRow + s * 0.3);
        ctx.lineTo(x + s * 0.6, yRow + s);
        ctx.lineTo(x - s * 0.2, yRow + s * 0.7);
        ctx.closePath();
        ctx.fill();
      }
    }
    void rr;
    ctx.fillStyle = 'rgba(139,152,168,0.65)';
    ctx.font = '600 10px system-ui';
    ctx.textAlign = 'left';
    ctx.fillText('GOAF (caved)', 8, h - 10);
    ctx.fillText('COAL', 8, 16);
    ctx.textAlign = 'right';
    ctx.fillText('RETREAT ↑', w - 8, 16);

    // --- supports
    this.hits = [];
    const pulse = 0.5 + 0.5 * Math.sin(now / 260);
    v.shields.forEach((s, i) => {
      const x = padX + i * sw + 1.5;
      const yTip = Y(s.retreat + 0.3);           // canopy tip near the AFC
      const bw = sw - 3;
      const lowered = s.st === 'advancing';
      const al = cur.alerts.get(s.id);
      const sel = s.id === this.selected;
      // canopy
      const fill = s.mean == null ? '#2A323D' : colorFor(PRESSURE_SCALE, s.mean);
      ctx.save();
      ctx.globalAlpha = lowered ? 0.55 : 1;
      ctx.fillStyle = '#1D2530';
      ctx.strokeStyle = sel ? '#E6EDF3' : '#3A4757';
      ctx.lineWidth = sel ? 2 : 1;
      ctx.beginPath();
      ctx.roundRect(x, yTip, bw, shieldLen, 3);
      ctx.fill();
      ctx.stroke();
      // pressure wash on the canopy
      ctx.globalAlpha = (lowered ? 0.25 : 0.55);
      ctx.fillStyle = fill;
      ctx.fillRect(x + 2, yTip + 2, bw - 4, shieldLen * 0.35);
      ctx.restore();
      // legs: L legs arranged in rows of two
      const rows = L / 2;
      s.legs.forEach((leg, j) => {
        const col = j % 2, rowj = Math.floor(j / 2);
        const lx = x + bw * (col === 0 ? 0.3 : 0.7);
        const ly = yTip + shieldLen * (rows === 1 ? 0.62 : 0.45 + 0.3 * rowj);
        const rad = Math.max(3, Math.min(bw * 0.17, 9));
        if (leg.q !== 'ok' || leg.v == null) {
          ctx.strokeStyle = '#5D6B7B';
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.arc(lx, ly, rad, 0, TAU);
          ctx.stroke();
          ctx.setLineDash([]);
          return;
        }
        const c = colorFor(PRESSURE_SCALE, leg.v);
        ctx.save();
        if (!lowered) {
          ctx.shadowColor = c;
          ctx.shadowBlur = 6 + 10 * clamp((leg.v - 250) / 170, 0, 1);
        }
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.arc(lx, ly, lowered ? rad * 0.65 : rad, 0, TAU);
        ctx.fill();
        ctx.restore();
      });
      // alert ring
      if (al) {
        const col = CAT_COLOR[al.category] || '#E5484D';
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.45 + 0.55 * pulse;
        if (al.category !== 'process') ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.roundRect(x - 3 - pulse * 2, yTip - 3 - pulse * 2, bw + 6 + pulse * 4, shieldLen + 6 + pulse * 4, 5);
        ctx.stroke();
        ctx.restore();
      }
      if (s.status === 'no_data') {
        ctx.fillStyle = 'rgba(11,15,20,0.6)';
        ctx.fillRect(x, yTip, bw, shieldLen);
      }
      // labels
      ctx.fillStyle = sel ? '#E6EDF3' : '#8B98A8';
      ctx.font = `${sel ? 700 : 500} ${sw < 26 ? 9 : 10}px system-ui`;
      ctx.textAlign = 'center';
      if (sw >= 18 || i % 2 === 0) ctx.fillText(s.id, x + bw / 2, yTip + shieldLen + 12);
      if (sw >= 34 && s.mean != null) {
        ctx.fillStyle = '#C9D3DD';
        ctx.font = '600 10px ui-monospace, Consolas, monospace';
        ctx.fillText(`${Math.round(s.mean)}`, x + bw / 2, yTip + shieldLen - 6);
      }
      this.hits.push({ id: s.id, x, y: yTip, w: bw, h: shieldLen + 14 });
    });

    // hover tooltip
    if (this.hover) {
      const s = v.shields.find((q) => q.id === this.hover);
      const b = this.hits.find((q) => q.id === this.hover);
      if (s && b) {
        const lines = [`${s.id} · ${s.st}`, ...s.legs.map((l) => `${l.ch}: ${l.v == null ? '—' : l.v.toFixed(1) + ' bar'}`),
          `retreat ${s.retreat.toFixed(1)} m`];
        const al = cur.alerts.get(s.id);
        if (al) lines.push(`${al.id}: ${al.title}`);
        ctx.font = '11px system-ui';
        const tw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 16;
        let tx = b.x + b.w + 8, ty = b.y;
        if (tx + tw > w) tx = b.x - tw - 8;
        ctx.fillStyle = 'rgba(15,20,27,0.95)';
        ctx.strokeStyle = '#2C3846';
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, lines.length * 15 + 10, 6);
        ctx.fill();
        ctx.stroke();
        ctx.textAlign = 'left';
        lines.forEach((l, k) => {
          ctx.fillStyle = k === 0 ? '#E6EDF3' : '#AAB6C3';
          ctx.fillText(l, tx + 8, ty + 18 + k * 15);
        });
      }
    }

    // HUD
    ctx.textAlign = 'left';
    ctx.font = '600 11px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#E6EDF3';
    const hud = `${fmtT(v.t)}   retreat ${meanRetreat.toFixed(1)} m   web ${web} m`;
    ctx.fillText(hud, padX, top - 14);
  }
}

// ------------------------------------------------------------------ section view
export class SectionView {
  constructor(canvas, timeline) {
    this.cv = canvas;
    this.tl = timeline;
    this.selected = 'S01';
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  loop(now) {
    if (this.cv.isConnected && this.cv.offsetParent !== null) this.draw(now);
    requestAnimationFrame(this.loop);
  }

  draw(now) {
    const v = this.tl.view(now);
    const { ctx, w, h } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, w, h);
    if (!v) return;
    const s = v.shields.find((q) => q.id === this.selected) || v.shields[0];
    const cur = v.cur;
    const yieldBar = cur.geometry.yield_bar || 420, setBar = cur.geometry.setting_bar || 250;
    const floorY = h - 34, roofY0 = 40;
    // extension: lowered during advance (canopy drops), full when set
    let ext = 1;
    if (s.st === 'advancing') {
      const f = s.phase / cur.adv;
      ext = 1 - 0.14 * Math.sin(Math.PI * clamp(f, 0, 1));
    }
    const roofY = roofY0 + (1 - ext) * 60;

    // strata above: layered rock with a load gradient by shield mean pressure
    const layers = ['#1B222C', '#202833', '#1A212A', '#232C38'];
    let y = 0;
    const lh = roofY0 / layers.length;
    layers.forEach((c) => {
      ctx.fillStyle = c;
      ctx.fillRect(0, y, w, lh + 1);
      y += lh;
    });
    const mean = s.mean ?? 0;
    const load = clamp((mean - setBar) / (yieldBar - setBar), 0, 1);
    const rg = ctx.createLinearGradient(0, 0, 0, roofY0);
    rg.addColorStop(0, 'rgba(229,72,77,0)');
    rg.addColorStop(1, `rgba(229,115,46,${0.08 + 0.4 * load})`);
    ctx.fillStyle = rg;
    ctx.fillRect(0, 0, w, roofY0);
    // load arrows
    const nA = 7;
    ctx.strokeStyle = `rgba(227,179,65,${0.35 + 0.6 * load})`;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = 2;
    for (let k = 0; k < nA; k++) {
      const ax = w * 0.18 + (k * w * 0.64) / (nA - 1);
      const len = 8 + 18 * load;
      ctx.beginPath();
      ctx.moveTo(ax, roofY0 - len - 4);
      ctx.lineTo(ax, roofY0 - 4);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ax - 4, roofY0 - 9);
      ctx.lineTo(ax + 4, roofY0 - 9);
      ctx.lineTo(ax, roofY0 - 3);
      ctx.fill();
    }
    // floor
    ctx.fillStyle = '#161C24';
    ctx.fillRect(0, floorY, w, h - floorY);
    ctx.fillStyle = '#2A3441';
    ctx.fillRect(0, floorY, w, 2);

    // base and canopy
    const bx0 = w * 0.16, bx1 = w * 0.84;
    ctx.fillStyle = '#2C3846';
    ctx.beginPath();
    ctx.roundRect(bx0, floorY - 16, bx1 - bx0, 16, 3);
    ctx.fill();
    ctx.fillStyle = '#3A4757';
    ctx.beginPath();
    ctx.moveTo(bx0 - 20, roofY);
    ctx.lineTo(bx1 + 30, roofY);
    ctx.lineTo(bx1 + 22, roofY + 14);
    ctx.lineTo(bx0 - 12, roofY + 14);
    ctx.closePath();
    ctx.fill();
    // gap between roof and canopy while lowered
    if (roofY > roofY0 + 1) {
      ctx.fillStyle = 'rgba(11,15,20,0.9)';
      ctx.fillRect(bx0 - 20, roofY0, bx1 - bx0 + 50, roofY - roofY0);
    }
    // legs (show two in elevation; with 4 legs the rear pair is offset)
    const legs = s.legs;
    const shown = legs.length === 4 ? [legs[0], legs[1], legs[2], legs[3]] : legs;
    shown.forEach((leg, j) => {
      const pair = Math.floor(j / 2), side = j % 2;
      const lx = w * (0.36 + 0.28 * side) + (pair ? 14 : 0);
      const top = roofY + 14, bot = floorY - 16;
      const cylW = pair ? 14 : 18;
      const vv = leg.v;
      const c = vv == null ? '#4A5563' : colorFor(PRESSURE_SCALE, vv);
      ctx.save();
      ctx.globalAlpha = pair ? 0.55 : 1;
      // outer cylinder
      ctx.fillStyle = '#1E2732';
      ctx.fillRect(lx - cylW / 2, top + (bot - top) * 0.45, cylW, (bot - top) * 0.55);
      // inner ram (chromed)
      const rg2 = ctx.createLinearGradient(lx - cylW / 3, 0, lx + cylW / 3, 0);
      rg2.addColorStop(0, '#8A949F');
      rg2.addColorStop(0.5, '#D6DEE6');
      rg2.addColorStop(1, '#6C7682');
      ctx.fillStyle = rg2;
      ctx.fillRect(lx - cylW / 3, top, (cylW * 2) / 3, (bot - top) * 0.5);
      // hydraulic fill level
      const fill = vv == null ? 0 : clamp(vv / yieldBar, 0, 1);
      ctx.fillStyle = c;
      ctx.globalAlpha = (pair ? 0.4 : 0.85);
      const fh = (bot - top) * 0.55 * fill;
      ctx.fillRect(lx - cylW / 2 + 2, bot - fh, cylW - 4, fh);
      ctx.restore();
    });

    // gauges
    const gR = Math.min(30, w / (legs.length * 2 + 2) - 6);
    legs.forEach((leg, j) => {
      const gx = w - (legs.length - j) * (gR * 2 + 12) - 4, gy = gR + 10;
      ctx.save();
      ctx.fillStyle = 'rgba(15,20,27,0.92)';
      ctx.strokeStyle = '#2C3846';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(gx, gy, gR, 0, TAU);
      ctx.fill();
      ctx.stroke();
      const a0 = Math.PI * 0.75, a1 = Math.PI * 2.25;
      const A = (p) => a0 + (a1 - a0) * clamp(p / 450, 0, 1);
      [[0, setBar, '#2E9C8F'], [setBar, 380, '#E3B341'], [380, yieldBar, '#E5732E'], [yieldBar, 450, '#E5484D']].forEach(([p0, p1, col]) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(gx, gy, gR - 4, A(p0), A(p1));
        ctx.stroke();
      });
      if (leg.v != null) {
        const a = A(leg.v);
        ctx.strokeStyle = '#E6EDF3';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gx, gy);
        ctx.lineTo(gx + Math.cos(a) * (gR - 8), gy + Math.sin(a) * (gR - 8));
        ctx.stroke();
        if (leg.v >= yieldBar - 3) {           // yield valve open
          ctx.fillStyle = `rgba(229,72,77,${0.4 + 0.5 * Math.abs(Math.sin(now / 150))})`;
          ctx.beginPath();
          ctx.arc(gx, gy, gR + 3, 0, TAU);
          ctx.fill();
        }
      }
      ctx.fillStyle = '#E6EDF3';
      ctx.font = '600 10px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(leg.v == null ? '—' : Math.round(leg.v), gx, gy + gR * 0.55);
      ctx.fillStyle = '#8B98A8';
      ctx.font = '9px system-ui';
      ctx.fillText(leg.ch.split('-')[1], gx, gy + gR + 11);
      ctx.restore();
    });

    // caption
    ctx.textAlign = 'left';
    ctx.fillStyle = '#E6EDF3';
    ctx.font = '700 12px system-ui';
    ctx.fillText(`${s.id}`, 10, h - 12);
    ctx.fillStyle = '#8B98A8';
    ctx.font = '11px system-ui';
    const phaseTxt = s.st === 'advancing' ? 'advancing · legs lowered' : s.st === 'setting' ? 'setting · pressure building' : 'loaded · carrying roof';
    ctx.fillText(phaseTxt, 44, h - 12);
  }
}
