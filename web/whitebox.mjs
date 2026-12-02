/** Tokenizer (filter, segment selection) and the white-box model. Mirrors cc_meter/tokenizer.py and cc_meter/whitebox.py. */
import {parseAFF} from './aff.mjs';

export const AXIS_IDS = ['power', 'positioning', 'coordination', 'reading', 'rhythm'];
const WINDOW = 4000, STEP = 2000, PER_AXIS = 12, LANE_W = .5, SV_FLOOR = .05;
const MIN_HELD_MS = 1000 / 60;   // one frame of a 60 Hz screen: a shorter hold or solid arc cannot be judged
const NOTES = new Set(['tap', 'hold', 'arc', 'flick']);
const DECORATIVE_CONTROLS = new Set(['trackdisplay', 'trackhide', 'trackshow', 'redline', 'arcahvdebris', 'arcahvdistort']);

const tooShort = e => (e.type === 'hold' || (e.type === 'arc' && !e.trace)) && e.end - e.t < MIN_HELD_MS;
const whiteTap = e => e.type === 'arc' && tooShort(e) && e.color === 3;
const laneX = lane => (lane - 1) * LANE_W - .25;
const roundEven = x => (Math.abs(x % 1) === .5 ? 2 * Math.round(x / 2) : Math.round(x));
const sum = values => values.reduce((a, b) => a + b, 0);
const lowerBound = (array, value) => { let lo = 0, hi = array.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (array[mid] < value) lo = mid + 1; else hi = mid; } return lo; };
const upperBound = (array, value) => { let lo = 0, hi = array.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (array[mid] <= value) lo = mid + 1; else hi = mid; } return lo; };

export function playable(doc) {
  const kept = [], groups = new Set();
  for (const e of doc.events) {
    if (e.type === 'scenecontrol' && DECORATIVE_CONTROLS.has(e.control)) continue;
    if (NOTES.has(e.type)) {
      const props = doc.groups[e.group];
      if (props.noinput || !(props.judgement_remap?.miss ?? 'miss').startsWith('miss')) continue;
      if (e.type === 'arc' && e.trace && !e.arctaps.length) continue;
      if (tooShort(e) && !whiteTap(e) && !(e.arctaps?.length)) continue;
      groups.add(e.group);
    }
    kept.push(e);
  }
  return {...doc, events: kept.filter(e => !(e.type === 'timing' && e.group !== 0 && !groups.has(e.group)))};
}

function contacts(doc) {
  const onsets = [], sustains = [], timings = [];
  for (const e of doc.events) {
    if (doc.groups[e.group].noinput) continue;
    const t = e.t;
    if (e.type === 'tap') onsets.push([t, laneX(e.lane), 0, 'floor']);
    else if (e.type === 'flick') onsets.push([t, e.x, e.y, e.y > 0 ? 'sky' : 'floor']);
    else if (e.type === 'hold') { onsets.push([t, laneX(e.lane), 0, 'floor']); sustains.push([t, e.end, 'hold', 0]); }
    else if (e.type === 'arc') {
      const span = Math.max(1, e.end - t);
      for (const at of e.arctaps) { const u = (at.t - t) / span; onsets.push([at.t, e.x0 + u * (e.x1 - e.x0), e.y0 + u * (e.y1 - e.y0), 'sky']); }
      if (whiteTap(e)) onsets.push([t, (e.x0 + e.x1) / 2, e.y0, 'sky']);
      if (!e.trace && !tooShort(e)) { onsets.push([t, e.x0, e.y0, 'arc']); sustains.push([t, e.end, 'arc', Math.abs(e.x1 - e.x0) + Math.abs(e.y1 - e.y0)]); }
    } else if (e.type === 'timing') timings.push(t);
  }
  onsets.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2] || (p[3] < q[3] ? -1 : p[3] > q[3] ? 1 : 0));
  return {onsets, sustains, timings};
}

export function windows(doc) {
  const {onsets, sustains, timings} = contacts(doc);
  if (!onsets.length) return [];
  const end = Math.max(Math.max(...onsets.map(o => o[0])), sustains.reduce((m, s) => Math.max(m, s[1]), 0));
  const times0 = onsets.map(o => o[0]), rows = [];
  const step = (p, q) => Math.abs(q[1] - p[1]) + Math.abs(q[2] - p[2]);
  for (let start = 0; start < Math.max(end, 1); start += STEP) {
    const a = start, b = start + WINDOW, hits = onsets.slice(lowerBound(times0, a), lowerBound(times0, b));
    if (!hits.length) continue;
    let travel = 0;
    for (let i = 1; i < hits.length; i++) travel += step(hits[i - 1], hits[i]);
    for (const [s0, s1, kind, path] of sustains)
      if (kind === 'arc' && s1 > a && s0 < b) travel += path * (Math.min(s1, b) - Math.max(s0, a)) / Math.max(1, s1 - s0);
    let together = 0;
    for (const o of hits)
      if (o[3] !== 'arc' && sustains.some(([s0, s1, kind]) => !(kind === 'hold' && s0 === o[0]) && s0 <= o[0] && o[0] <= s1)) together++;
    const layer = o => (o[3] === 'floor' ? 'floor' : 'sky');
    let switches = 0;
    for (let i = 1; i < hits.length; i++) if (layer(hits[i - 1]) !== layer(hits[i]) && hits[i][0] > hits[i - 1][0]) switches++;
    const times = [...new Set(hits.map(o => o[0]))].sort((x, y) => x - y), gaps = [];
    for (let i = 1; i < times.length; i++) gaps.push(times[i] - times[i - 1]);
    let changes = 0;
    for (let i = 1; i < gaps.length; i++) if (Math.abs(Math.log(gaps[i] / gaps[i - 1])) > .12) changes++;
    const sv = timings.filter(t => a <= t && t < b).length;
    rows.push({start: a, end: b, power: hits.length, positioning: travel, coordination: together, reading_switch: switches, reading_sv: sv, reading: switches + sv, rhythm: changes});
  }
  return rows;
}

function take(rows, key, n) {
  // Counts are compared to 9 decimals, so the order does not depend on how a sum of floats happens to round.
  const q = i => Math.round(rows[i][key] * 1e9) / 1e9;
  const out = [], order = rows.map((_, i) => i).sort((i, j) => q(j) - q(i) || rows[i].start - rows[j].start);
  for (const i of order) {
    if (rows[i][key] <= 0 && out.length) break;
    if (out.every(j => Math.abs(rows[i].start - rows[j].start) >= WINDOW)) out.push(i);
    if (out.length === n) break;
  }
  return out;
}

export function select(rows) {
  const picks = {};
  for (const axis of AXIS_IDS) {
    if (axis !== 'reading') { picks[axis] = take(rows, axis, PER_AXIS); continue; }
    const a = take(rows, 'reading_switch', PER_AXIS / 2), b = take(rows, 'reading_sv', PER_AXIS).filter(i => !a.includes(i));
    let chosen = a.concat(b.slice(0, PER_AXIS - a.length));
    if (chosen.length < PER_AXIS) chosen = chosen.concat(take(rows, 'reading_switch', PER_AXIS).filter(i => !chosen.includes(i)).slice(0, PER_AXIS - chosen.length));
    picks[axis] = chosen;
  }
  return picks;
}

function extract(doc, HP) {
  let hits = [];
  const holds = [], arcs = [], timing = new Map();
  for (const e of doc.events) {
    const t = e.t, g = e.group;
    if (e.type === 'tap') hits.push({t, x: laneX(e.lane), y: 0, kind: 'floor', w: LANE_W, g});
    else if (e.type === 'flick') hits.push({t, x: e.x, y: e.y, kind: e.y > 0 ? 'sky' : 'floor', w: HP.sky_width, g});
    else if (e.type === 'hold') { hits.push({t, x: laneX(e.lane), y: 0, kind: 'floor', w: LANE_W, g}); holds.push([t, e.end, laneX(e.lane)]); }
    else if (e.type === 'arc') {
      const span = Math.max(1, e.end - t);
      for (const at of e.arctaps) { const u = (at.t - t) / span; hits.push({t: at.t, x: e.x0 + u * (e.x1 - e.x0), y: e.y0 + u * (e.y1 - e.y0), kind: 'sky', w: HP.sky_width, g}); }
      if (whiteTap(e)) hits.push({t, x: (e.x0 + e.x1) / 2, y: e.y0, kind: 'sky', w: Math.max(.05, Math.abs(e.x1 - e.x0)), g});
      if (!e.trace && !tooShort(e)) {
        const arc = {t0: t, t1: e.end, x0: e.x0, y0: e.y0, x1: e.x1, y1: e.y1, color: e.color};
        arcs.push(arc); hits.push({t, x: e.x0, y: e.y0, kind: 'arc', w: HP.sky_width, g, arc});
      }
    } else if (e.type === 'timing') { if (!timing.has(g)) timing.set(g, []); timing.get(g).push([t, e.bpm]); }
  }
  // An arc piece that starts when another piece of the same colour ends (or within the short time an arc may be let
  // go without breaking) is the same finger still down, not a new hit.
  const latest = new Map();
  for (const a of [...arcs].sort((p, q) => p.t0 - q.t0 || p.t1 - q.t1)) {
    const end = latest.get(a.color);
    a.joint = end !== undefined && end < a.t1 && a.t0 - end <= HP.arc_grace * 1000;
    latest.set(a.color, Math.max(a.t1, end || 0));
  }
  // A sky tap drawn exactly on the head of an arc that starts at that moment is the same touch as the arc head.
  const heads = new Map();
  for (const h of hits) if (h.kind === 'arc') { if (!heads.has(h.t)) heads.set(h.t, []); heads.get(h.t).push(h); }
  hits = hits.filter(h => !(h.kind === 'sky' && (heads.get(h.t) || []).some(o => Math.abs(h.x - o.x) + Math.abs(h.y - o.y) < HP.sky_width / 2)));
  for (const h of hits) h.w *= Math.max(.05, Number(doc.groups[h.g].judgesizex ?? 1));
  hits.sort((p, q) => p.t - q.t);
  holds.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]);
  for (const rows of timing.values()) rows.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  return {hits, holds, arcs, timing};
}

function arcAt(arc, t) {
  const u = Math.min(1, Math.max(0, (t - arc.t0) / Math.max(1, arc.t1 - arc.t0)));
  return [arc.x0 + u * (arc.x1 - arc.x0), arc.y0 + u * (arc.y1 - arc.y0)];
}

/** Scroll speed as the player sees it: the mean bpm over a short stretch, so stutter timings read as their average. */
class Scroll {
  constructor(timing, hits, HP) {
    this.rows = new Map(); this.window = HP.sv_window * 1000;
    for (const [g, rows] of timing) {
      const t = rows.map(r => r[0]), b = rows.map(r => r[1]), area = [0];
      for (let i = 1; i < t.length; i++) area.push(area[i - 1] + (t[i] - t[i - 1]) * b[i - 1]);
      this.rows.set(g, {t, b, area});
    }
    const seen = hits.map(h => Math.abs(this.mean(h.g, h.t))).sort((x, y) => x - y);
    this.base = (seen.length ? seen[seen.length >> 1] : 0) || 120;
  }
  integral(g, t) { const {t: ts, b, area} = this.rows.get(g), i = Math.max(0, upperBound(ts, t) - 1); return area[i] + (t - ts[i]) * b[i]; }
  mean(g, t) {
    if (!this.rows.has(g)) g = 0;
    if (!this.rows.has(g)) return 120;
    return (this.integral(g, t) - this.integral(g, t - this.window)) / this.window;
  }
}

function events(doc, HP) {
  const {hits, holds, timing} = extract(doc, HP);
  const out = {burst: [], stamina: [], positioning: [], coordination: [], reading: [], rhythm: []};
  const scroll = new Scroll(timing, hits, HP), groups = [];
  for (const h of hits) {
    if (groups.length && h.t - groups.at(-1)[0] <= HP.chord_window * 1000) groups.at(-1)[1].push(h);
    else groups.push([h.t, [h]]);
  }
  const pos = [[0, 0], [1, 0]], last = [null, null], arc = [null, null], interval = [null, null];
  const arcVelocity = a => { const d = Math.max(HP.min_arc_time, (a.t1 - a.t0) / 1000); return [(a.x1 - a.x0) / d, (a.y1 - a.y0) / d]; };
  const handPos = (h, t) => {
    if (arc[h] !== null) {
      if (t <= arc[h].t1) return arcAt(arc[h], t);
      pos[h] = [arc[h].x1, arc[h].y1]; last[h] = Math.max(last[h] || 0, arc[h].t1); arc[h] = null;
    }
    return pos[h];
  };
  const busy = (h, t) => arc[h] !== null && arc[h].t0 <= t && t < arc[h].t1;
  let prevT = null, prevXY = null, prevDt = null, recent = [];
  const summary = [];
  for (const [t, hs] of groups) {
    handPos(0, t); handPos(1, t);
    const heads = hs.filter(x => x.kind === 'arc'), taps = hs.filter(x => x.kind !== 'arc'), assigned = [];
    for (const x of heads) {
      const a = x.arc;
      let h;
      if (a.color === 0 || a.color === 1) h = a.color;
      else { const key = k => Math.abs(handPos(k, t)[0] - x.x) + (busy(k, t) ? 5 : 0); h = key(1) < key(0) ? 1 : 0; }
      assigned.push([x, h, arc[h]]);
    }
    const starting = new Map(); for (const [x, k] of assigned) starting.set(k, x.arc);
    const moving = k => starting.get(k) || (busy(k, t) ? arc[k] : null);
    const free = [0, 1].filter(h => moving(h) === null);
    taps.sort((p, q) => p.x - q.x);
    taps.forEach((x, i) => {
      let h;
      if (free.length === 1) h = free[0];
      else if (free.length === 2) {
        if (taps.length > 1) h = i < taps.length / 2 ? 0 : 1;
        else { const d0 = Math.abs(handPos(0, t)[0] - x.x), d1 = Math.abs(handPos(1, t)[0] - x.x), p0 = x.x < .5 ? 0 : 1, p1 = x.x < .5 ? 1 : 0; h = d1 < d0 || (d1 === d0 && p1 < p0) ? 1 : 0; }
      } else h = Math.abs(handPos(1, t)[0] - x.x) < Math.abs(handPos(0, t)[0] - x.x) ? 1 : 0;
      assigned.push([x, h, null]);
    });
    const fresh = hs.filter(x => !(x.kind === 'arc' && x.arc.joint)), m = Math.max(1, fresh.length);
    let power = 0;
    for (const [x, h, previous] of assigned) {
      const [px, py] = previous === null || x.kind !== 'arc' ? handPos(h, t) : [previous.x1, previous.y1];
      const dt = last[h] !== null ? Math.max(HP.min_dt, (t - last[h]) / 1000) : HP.first_dt;
      const d = Math.abs(x.x - px) + Math.abs(x.y - py), other = 1 - h;
      if (!(x.kind === 'arc' && x.arc.joint)) power += (1 / dt) * (1 + HP.jack_gain * Math.exp(-d / (HP.jack_width * LANE_W)));
      const reach = Math.max(0, -.5 - x.x, x.x - 1.5) + Math.max(0, x.y - 1);
      out.positioning.push([t, Math.log2(1 + d / x.w) / dt * (1 + HP.boundary_gain * reach / LANE_W)]);
      if (x.kind === 'arc') {
        const a = x.arc, v = arcVelocity(a), path = Math.abs(a.x1 - a.x0) + Math.abs(a.y1 - a.y0), dur = Math.max(HP.min_arc_time, (a.t1 - a.t0) / 1000);
        out.positioning.push([t, Math.log2(1 + path / x.w) / dur]);                           // following the arc
        if (previous !== null && Math.abs(previous.t1 - t) <= 1 && d < .05) {                 // turn at a joint
          const pv = arcVelocity(previous), dv = Math.abs(v[0] - pv[0]) + Math.abs(v[1] - pv[1]);
          out.positioning.push([t, Math.log2(1 + dv * HP.turn_time / x.w) / HP.turn_time]);
        }
        const partner = moving(other);
        if (partner !== null && !(starting.has(other) && other < h)) {                         // two arcs moving differently
          const ov = arcVelocity(partner); out.coordination.push([t, (Math.abs(v[0] - ov[0]) + Math.abs(v[1] - ov[1])) / LANE_W]);
        }
      } else {
        let held = 0;
        for (const [h0, h1, hx] of holds) if (h0 < t && t < h1) held += (hx < .5) === (h === 0) ? HP.same_hand_hold : 1;
        let load = held / dt;
        const partner = moving(other);
        if (partner !== null) { const ov = arcVelocity(partner); load += (1 + (Math.abs(ov[0]) + Math.abs(ov[1])) / LANE_W / HP.arc_speed_unit) / dt; }
        if (interval[other] !== null && last[other] !== null && t - last[other] < 1000 && last[h] !== null) {
          const r = Math.log2(dt / interval[other]); load += Math.abs(r - roundEven(r)) / dt;   // hands in different rhythms
        }
        if (load) out.coordination.push([t, load]);
      }
      const now = scroll.mean(x.g, x.t), before = scroll.mean(x.g, x.t - HP.sv_window * 1000);
      const ratio = Math.min(HP.scroll_cap, Math.abs(now) / scroll.base);
      if (ratio > 1) out.reading.push([t, HP.visibility_gain * (ratio - 1)]);                  // less time to see the note
      const change = Math.min(HP.sv_cap, Math.abs(Math.log((Math.abs(now) + 1) / (Math.abs(before) + 1)))) + ((now < 0) !== (before < 0) ? 1 : 0);
      if (change > SV_FLOOR) out.reading.push([t, HP.sv_gain * change]);                       // the scroll speed just changed
    }
    for (const [x, h] of assigned) {
      if (x.kind === 'arc') {
        if (!x.arc.joint) { interval[h] = last[h] !== null ? Math.max(HP.min_dt, (t - last[h]) / 1000) : HP.first_dt; last[h] = t; }
        arc[h] = x.arc;
      } else { interval[h] = last[h] !== null ? Math.max(HP.min_dt, (t - last[h]) / 1000) : HP.first_dt; last[h] = t; pos[h] = [x.x, x.y]; }
    }
    if (!fresh.length) continue;                                                               // only arc joints at this moment
    const value = power / m * Math.pow(m, HP.chord_power);
    out.burst.push([t, value]); out.stamina.push([t, value]);
    const lx = handPos(0, t)[0], rx = handPos(1, t)[0];
    if (lx - rx > 0) out.reading.push([t, (lx - rx) / LANE_W]);                                // hands crossed
    const y = sum(fresh.map(x => x.y)) / fresh.length, cx = sum(fresh.map(x => x.x)) / fresh.length;
    if (prevT !== null) {
      const dt = Math.max(HP.min_dt, (t - prevT) / 1000);
      out.reading.push([t, Math.abs(y - prevXY[1]) / dt]);                                     // sky/floor height change
      let typical = dt;
      if (recent.length) { const s = [...recent].sort((p, q) => p - q), n = s.length; typical = n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; }
      const rate = Math.sqrt(1 / typical / HP.rhythm_rate);
      if (prevDt !== null) { const r = dt / prevDt, log2r = Math.log2(r); out.rhythm.push([t, rate * Math.abs(Math.log(r)) * (HP.ratio_floor + Math.abs(log2r - roundEven(log2r)))]); }
      if (recent.length && dt > HP.rest_factor * typical) out.rhythm.push([t, rate * Math.min(HP.rest_cap, Math.log(dt / typical))]);
      summary.push([t, dt, cx - prevXY[0], y - prevXY[1]]); recent = recent.concat([dt]).slice(-8); prevDt = dt;
    }
    prevT = t; prevXY = [cx, y];
  }
  return {out, summary};
}

function accumulate(rows, keep) {
  rows = [...rows].sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const times = [], load = [];
  let current = 0, previous = null;
  for (const [t, v] of rows) {
    if (previous !== null) current *= Math.pow(keep, (t - previous) / 1000);
    current += v; times.push(t); load.push(current); previous = t;
  }
  return {times, load};
}

function entropy(keys) {
  const n = keys.length;
  if (n < 2) return 0;
  const counts = new Map(); for (const k of keys) counts.set(k, (counts.get(k) || 0) + 1);
  let total = 0; for (const c of counts.values()) total += c / n * Math.log2(c / n);
  return -total;
}

function segmentValues(doc, starts, HP) {
  const {out: ev, summary} = events(doc, HP);
  const burst = accumulate(ev.burst, Math.pow(.5, 1 / HP.burst_half_life)), stamina = accumulate(ev.stamina, Math.pow(.5, 1 / HP.stamina_half_life));
  const series = Object.fromEntries(['positioning', 'coordination', 'reading', 'rhythm'].map(k => [k, accumulate(ev[k], HP.decay)]));
  const times = summary.map(s => s[0]);
  const peak = ({times: t, load}, a) => { let best = 0, found = false; for (let i = lowerBound(t, a), j = lowerBound(t, a + WINDOW); i < j; i++) { if (!found || load[i] > best) best = load[i]; found = true; } return found ? best : 0; };
  const result = Object.fromEntries(AXIS_IDS.map(k => [k, []]));
  for (const a of starts) {
    const rows = summary.slice(lowerBound(times, a), lowerBound(times, a + WINDOW)), rate = rows.length / (WINDOW / 1000);
    const moves = entropy(rows.map(r => `${roundEven(r[2] / LANE_W * 2) / 2 + 0},${roundEven(r[3] * 2) / 2 + 0}`));   // how unpredictable the next position is
    const gaps = entropy(rows.map(r => String(roundEven(Math.log(r[1]) / HP.interval_bin) + 0)));                     // how unpredictable the next interval is
    result.power.push(peak(burst, a) + HP.stamina_weight * peak(stamina, a));
    result.positioning.push(peak(series.positioning, a));
    result.coordination.push(peak(series.coordination, a));
    result.reading.push(peak(series.reading, a) + HP.entropy_gain * moves * rate);
    result.rhythm.push(rate ? peak(series.rhythm, a) + HP.entropy_gain * gaps * rate * Math.sqrt(rate / HP.rhythm_rate) : 0);
  }
  return result;
}

function chartValue(loads, peakWeight) {
  if (!loads.length) return 0;
  const sorted = [...loads].sort((p, q) => q - p), w = sorted.map((_, i) => Math.pow(peakWeight, i));
  return sum(sorted.map((p, i) => p * w[i])) / sum(w);
}

/** AFF text -> five axis levels, CC, and the level of every selected segment. */
export function predict(source, weights) {
  const doc = playable(parseAFF(source)), HP = weights.model, o = weights.output;
  const rows = windows(doc), picks = rows.length ? select(rows) : Object.fromEntries(AXIS_IDS.map(a => [a, []]));
  const starts = Object.fromEntries(AXIS_IDS.map(a => [a, picks[a].map(i => rows[i].start)]));
  const union = [...new Set(AXIS_IDS.flatMap(a => starts[a]))].sort((p, q) => p - q);
  const values = union.length ? segmentValues(doc, union, HP) : null, at = new Map(union.map((s, i) => [s, i]));
  const level = (a, load) => o.exchange[a] * Math.log1p(load / o.load_unit[a]);
  const loads = Object.fromEntries(AXIS_IDS.map(a => [a, starts[a].map(s => values[a][at.get(s)])]));
  const axes = AXIS_IDS.map(a => level(a, chartValue(loads[a], o.peak_weight)));
  return {axes, cc: sum(AXIS_IDS.map((a, i) => o.cc_weight[a] * axes[i])),
          segments: Object.fromEntries(AXIS_IDS.map(a => [a, starts[a].map((s, i) => ({start_ms: s, level: level(a, loads[a][i])}))]))};
}
