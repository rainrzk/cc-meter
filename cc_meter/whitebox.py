"""White-box model: arithmetic only, nothing trained.

Events -> per-axis loads (a simple two-hand assignment, times and positions) -> loads accumulate and decay over
time -> peak per segment -> a chart's segments are combined, later peaks weighing less -> level = exchange *
ln(1 + load / load_unit) -> CC = weighted sum of the five levels (weights sum to 1, no bias).
Every constant is a hyperparameter set from outside the pipeline (weights/whitebox.json).
"""
import bisect, json, math
from pathlib import Path
from .parser import parse_text
from .tokenizer import AXES, playable, select, too_short, white_tap, windows
from collections import Counter
import numpy as np

WINDOW = 4000
LANE_W = .5
HP = dict(
    min_dt=.05,                 # s, shortest interval a hand is credited with
    chord_window=.025,          # s, hits this close together are one moment (flams are not 40 hits per second)
    arc_grace=.1,               # s, a gap this short between two arc pieces of one colour does not need a new touch
    min_arc_time=.1,            # s, arc pieces shorter than this move the hand as if they lasted this long
    scroll_cap=4.,              # scroll speed relative to the chart's usual speed is counted up to this ratio
    sv_cap=3., sv_gain=1.,      # a scroll change is the log ratio of the speed now to the speed sv_window earlier
    entropy_gain=1.,            # weight of 'how unpredictable the next position / interval is'
    first_dt=1.,                # s, interval assumed for a hand's first hit
    jack_gain=.5, jack_width=.25,   # same-hand repeat near the same place; width in lane widths
    chord_power=.7,             # m simultaneous notes count as m ** chord_power
    burst_half_life=.5, stamina_half_life=8., stamina_weight=.5,
    decay=.3,                   # other loads: share left after one second
    boundary_gain=.5, turn_time=.25, sky_width=.5,
    arc_speed_unit=4.,          # lane widths per second that double the cost of tapping beside a moving arc
    same_hand_hold=1.5,
    sv_window=1., visibility_gain=.5,
    ratio_floor=.3, rest_factor=4., rest_cap=math.log(8), rhythm_rate=8., interval_bin=.2,
    peak_weight=.9,             # a chart's segments, strongest first, weigh peak_weight ** rank
)
SV_FLOOR = .05                  # smaller scroll changes are not noticed


def lane_x(lane): return (lane - 1) * LANE_W - .25


def extract(doc):
    hits, holds, arcs, timing = [], [], [], {}
    for e in doc.events:
        t, g = e['t'], e['group']
        if e['type'] == 'tap': hits.append(dict(t=t, x=lane_x(e['lane']), y=0., kind='floor', w=LANE_W, g=g))
        elif e['type'] == 'flick': hits.append(dict(t=t, x=e['x'], y=e['y'], kind='sky' if e['y'] > 0 else 'floor', w=HP['sky_width'], g=g))
        elif e['type'] == 'hold':
            hits.append(dict(t=t, x=lane_x(e['lane']), y=0., kind='floor', w=LANE_W, g=g)); holds.append((t, e['end'], lane_x(e['lane'])))
        elif e['type'] == 'arc':
            span = max(1, e['end'] - t)
            for at in e.get('arctaps', []):
                u = (at['t'] - t) / span
                hits.append(dict(t=at['t'], x=e['x0'] + u * (e['x1'] - e['x0']), y=e['y0'] + u * (e['y1'] - e['y0']), kind='sky', w=HP['sky_width'], g=g))
            if white_tap(e):
                # A white arc too short to be held is a sky tap of variable width: its width is the arc's horizontal span.
                hits.append(dict(t=t, x=(e['x0'] + e['x1']) / 2, y=e['y0'], kind='sky', w=max(.05, abs(e['x1'] - e['x0'])), g=g))
            if not e['trace'] and not too_short(e):
                arc = dict(t0=t, t1=e['end'], x0=e['x0'], y0=e['y0'], x1=e['x1'], y1=e['y1'], color=e['color'])
                arcs.append(arc); hits.append(dict(t=t, x=e['x0'], y=e['y0'], kind='arc', w=HP['sky_width'], g=g, arc=arc))
        elif e['type'] == 'timing': timing.setdefault(g, []).append((t, e['bpm']))
    # An arc piece that starts when another piece of the same colour ends (or within the short time an arc may be
    # let go without breaking) is the same finger still down, not a new hit. A jump in place still counts as movement.
    latest = {}
    for a in sorted(arcs, key=lambda a: (a['t0'], a['t1'])):
        end = latest.get(a['color'])
        a['joint'] = end is not None and end < a['t1'] and a['t0'] - end <= HP['arc_grace'] * 1000
        latest[a['color']] = max(a['t1'], end or 0)
    # A sky tap drawn exactly on the head of an arc that starts at that moment is the same touch as the arc head.
    heads = {}
    for h in hits:
        if h['kind'] == 'arc': heads.setdefault(h['t'], []).append(h)
    hits = [h for h in hits if not (h['kind'] == 'sky' and any(abs(h['x'] - o['x']) + abs(h['y'] - o['y']) < HP['sky_width'] / 2 for o in heads.get(h['t'], [])))]
    for h in hits:   # a group may make its judgement area wider or narrower (ArcCreate judgesizex)
        h['w'] *= max(.05, float(doc.groups[h['g']].get('property_values', {}).get('judgesizex', 1.)))
    hits.sort(key=lambda h: h['t']); holds.sort()
    for rows in timing.values(): rows.sort()
    return hits, holds, arcs, timing


def arc_at(arc, t):
    u = min(1., max(0., (t - arc['t0']) / max(1, arc['t1'] - arc['t0'])))
    return arc['x0'] + u * (arc['x1'] - arc['x0']), arc['y0'] + u * (arc['y1'] - arc['y0'])


def arc_velocity(arc):
    d = max(HP['min_arc_time'], (arc['t1'] - arc['t0']) / 1000)
    return (arc['x1'] - arc['x0']) / d, (arc['y1'] - arc['y0']) / d


class Scroll:
    """Scroll speed as the player sees it: the mean bpm over a short stretch, so stutter timings (0 / huge, frame by frame) read as their average."""
    def __init__(self, timing, hits):
        self.rows = {}
        for g, rows in timing.items():
            t = [r[0] for r in rows]; b = [r[1] for r in rows]
            area = np.concatenate([[0.], np.cumsum(np.diff(t) * np.array(b[:-1]))]) if len(t) > 1 else np.zeros(1)
            self.rows[g] = (t, b, area)
        seen = sorted(abs(self.mean(h['g'], h['t'])) for h in hits)
        self.base = (seen[len(seen) // 2] if seen else 0.) or 120.

    def integral(self, g, t):
        ts, b, area = self.rows[g]; i = max(0, bisect.bisect_right(ts, t) - 1)
        return area[i] + (t - ts[i]) * b[i]

    def mean(self, g, t):
        """Signed mean bpm over the sv_window before t."""
        if g not in self.rows: g = 0
        if g not in self.rows: return 120.
        w = HP['sv_window'] * 1000
        return (self.integral(g, t) - self.integral(g, t - w)) / w


def events(doc):
    """Per-axis list of (time_ms, load) and the grouped hits used for the per-segment entropy terms."""
    hits, holds, arcs, timing = extract(doc)
    out = {k: [] for k in ['burst', 'stamina', 'positioning', 'coordination', 'reading', 'rhythm']}
    scroll = Scroll(timing, hits)
    groups = []
    for h in hits:
        if groups and h['t'] - groups[-1][0] <= HP['chord_window'] * 1000: groups[-1][1].append(h)
        else: groups.append((h['t'], [h]))
    pos = [(0., 0.), (1., 0.)]; last = [None, None]; arc = [None, None]; interval = [None, None]
    def hand_pos(h, t):
        if arc[h] is not None:
            if t <= arc[h]['t1']: return arc_at(arc[h], t)
            pos[h] = (arc[h]['x1'], arc[h]['y1']); last[h] = max(last[h] or 0, arc[h]['t1']); arc[h] = None
        return pos[h]
    def busy(h, t): return arc[h] is not None and arc[h]['t0'] <= t < arc[h]['t1']
    prev_t = prev_y = prev_dt = None; recent = []; summary = []
    for t, hs in groups:
        for h in (0, 1): hand_pos(h, t)
        heads = [x for x in hs if x['kind'] == 'arc']; taps = [x for x in hs if x['kind'] != 'arc']
        assigned = []
        for x in heads:
            a = x['arc']; h = a['color'] if a['color'] in (0, 1) else min((0, 1), key=lambda k: abs(hand_pos(k, t)[0] - x['x']) + (5 if busy(k, t) else 0))
            previous = arc[h]; assigned.append((x, h, previous));
        starting = {k: x['arc'] for x, k, _ in assigned}          # arcs that begin at this very moment (joints included)
        moving = lambda k: starting.get(k) or (arc[k] if busy(k, t) else None)
        free = [h for h in (0, 1) if moving(h) is None]
        taps.sort(key=lambda x: x['x'])
        for i, x in enumerate(taps):
            if len(free) == 1: h = free[0]
            elif len(free) == 2:
                h = (0 if i < len(taps) / 2 else 1) if len(taps) > 1 else min((0, 1), key=lambda k: (abs(hand_pos(k, t)[0] - x['x']), 0 if (x['x'] < .5) == (k == 0) else 1))
            else: h = min((0, 1), key=lambda k: abs(hand_pos(k, t)[0] - x['x']))
            assigned.append((x, h, None))
        fresh = [x for x in hs if not (x['kind'] == 'arc' and x['arc']['joint'])]   # real onsets: joints excluded
        m = max(1, len(fresh)); power = 0.
        for x, h, previous in assigned:
            px, py = hand_pos(h, t) if previous is None or x['kind'] != 'arc' else (previous['x1'], previous['y1'])
            dt = max(HP['min_dt'], (t - last[h]) / 1000) if last[h] is not None else HP['first_dt']
            d = abs(x['x'] - px) + abs(x['y'] - py); other = 1 - h
            if not (x['kind'] == 'arc' and x['arc']['joint']):
                power += (1 / dt) * (1 + HP['jack_gain'] * math.exp(-d / (HP['jack_width'] * LANE_W)))
            reach = max(0., -.5 - x['x'], x['x'] - 1.5) + max(0., x['y'] - 1.)
            out['positioning'].append((t, math.log2(1 + d / x['w']) / dt * (1 + HP['boundary_gain'] * reach / LANE_W)))
            if x['kind'] == 'arc':
                a = x['arc']; v = arc_velocity(a); path = abs(a['x1'] - a['x0']) + abs(a['y1'] - a['y0']); dur = max(HP['min_arc_time'], (a['t1'] - a['t0']) / 1000)
                out['positioning'].append((t, math.log2(1 + path / x['w']) / dur))                       # following the arc
                if previous is not None and abs(previous['t1'] - t) <= 1 and d < .05:                      # turn at a joint
                    pv = arc_velocity(previous); dv = abs(v[0] - pv[0]) + abs(v[1] - pv[1])
                    out['positioning'].append((t, math.log2(1 + dv * HP['turn_time'] / x['w']) / HP['turn_time']))
                partner = moving(other)
                if partner is not None and not (other in starting and other < h):                         # two arcs moving differently (once per pair)
                    ov = arc_velocity(partner); out['coordination'].append((t, (abs(v[0] - ov[0]) + abs(v[1] - ov[1])) / LANE_W))
            else:
                held = sum(HP['same_hand_hold'] if (hx < .5) == (h == 0) else 1. for h0, h1, hx in holds if h0 < t < h1)
                load = held / dt
                partner = moving(other)
                if partner is not None:
                    ov = arc_velocity(partner); load += (1 + (abs(ov[0]) + abs(ov[1])) / LANE_W / HP['arc_speed_unit']) / dt
                if interval[other] is not None and last[other] is not None and t - last[other] < 1000 and last[h] is not None:
                    r = math.log2(dt / interval[other]); load += abs(r - round(r)) / dt                   # hands in different rhythms
                if load: out['coordination'].append((t, load))
            if True:
                now = scroll.mean(x['g'], x['t']); before = scroll.mean(x['g'], x['t'] - HP['sv_window'] * 1000)
                ratio = min(HP['scroll_cap'], abs(now) / scroll.base)
                if ratio > 1: out['reading'].append((t, HP['visibility_gain'] * (ratio - 1)))                # less time to see the note
                change = min(HP['sv_cap'], abs(math.log((abs(now) + 1) / (abs(before) + 1)))) + (1. if (now < 0) != (before < 0) else 0.)
                if change > SV_FLOOR: out['reading'].append((t, HP['sv_gain'] * change))                                  # the scroll speed just changed
        for x, h, previous in assigned:
            if x['kind'] == 'arc':
                if not x['arc']['joint']:
                    interval[h] = max(HP['min_dt'], (t - last[h]) / 1000) if last[h] is not None else HP['first_dt']; last[h] = t
                arc[h] = x['arc']
            else:
                interval[h] = max(HP['min_dt'], (t - last[h]) / 1000) if last[h] is not None else HP['first_dt']; last[h] = t
                pos[h] = (x['x'], x['y'])
        if not fresh:
            continue                                   # only arc joints at this moment: no onset for power, reading or rhythm
        value = power / m * m ** HP['chord_power']
        out['burst'].append((t, value)); out['stamina'].append((t, value))
        lx, _ = hand_pos(0, t); rx, _ = hand_pos(1, t)
        if lx - rx > 0: out['reading'].append((t, (lx - rx) / LANE_W))                                   # hands crossed
        y = float(np.mean([x['y'] for x in fresh])); cx = float(np.mean([x['x'] for x in fresh]))
        if prev_t is not None:
            dt = max(HP['min_dt'], (t - prev_t) / 1000)
            out['reading'].append((t, abs(y - prev_y[1]) / dt))                                          # sky/floor height change
            typical = float(np.median(recent)) if recent else dt; rate = (1 / typical / HP['rhythm_rate']) ** .5
            if prev_dt is not None:
                r = dt / prev_dt; log2r = math.log2(r)
                out['rhythm'].append((t, rate * abs(math.log(r)) * (HP['ratio_floor'] + abs(log2r - round(log2r)))))
            if recent and dt > HP['rest_factor'] * typical:
                out['rhythm'].append((t, rate * min(HP['rest_cap'], math.log(dt / typical))))
            summary.append((t, dt, cx - prev_y[0], y - prev_y[1])); recent = (recent + [dt])[-8:]; prev_dt = dt
        prev_t, prev_y = t, (cx, y)
    return out, summary


def accumulate(rows, half_life=None):
    rows = sorted(rows); times = np.array([r[0] for r in rows], float); load = np.zeros(len(rows))
    keep = .5 ** (1 / half_life) if half_life else HP['decay']; current = 0.; previous = None
    for i, (t, v) in enumerate(rows):
        if previous is not None: current *= keep ** ((t - previous) / 1000)
        current += v; load[i] = current; previous = t
    return times, load


def entropy(values):
    n = len(values)
    if n < 2: return 0.
    return -sum(c / n * math.log2(c / n) for c in Counter(values).values())


def segment_values(doc, starts):
    """Raw (uncalibrated) value of each axis in each 4-second window starting at `starts`."""
    ev, summary = events(doc)
    burst = accumulate(ev['burst'], HP['burst_half_life']); stamina = accumulate(ev['stamina'], HP['stamina_half_life'])
    series = dict(positioning=accumulate(ev['positioning']), coordination=accumulate(ev['coordination']), reading=accumulate(ev['reading']), rhythm=accumulate(ev['rhythm']))
    times = np.array([s[0] for s in summary], float)
    def peak(pair, a):
        t, v = pair; i, j = np.searchsorted(t, a), np.searchsorted(t, a + WINDOW)
        return float(v[i:j].max()) if j > i else 0.
    out = {k: [] for k in AXES}
    for a in starts:
        i, j = np.searchsorted(times, a), np.searchsorted(times, a + WINDOW); rows = summary[i:j]
        rate = len(rows) / (WINDOW / 1000)
        moves = entropy([(round(dx / LANE_W * 2) / 2, round(dy * 2) / 2) for _, _, dx, dy in rows])     # how unpredictable the next position is
        gaps = entropy([round(math.log(dt) / HP['interval_bin']) for _, dt, _, _ in rows])              # how unpredictable the next interval is
        out['power'].append(peak(burst, a) + HP['stamina_weight'] * peak(stamina, a))
        out['positioning'].append(peak(series['positioning'], a))
        out['coordination'].append(peak(series['coordination'], a))
        out['reading'].append(peak(series['reading'], a) + HP['entropy_gain'] * moves * rate)
        out['rhythm'].append(peak(series['rhythm'], a) + HP['entropy_gain'] * gaps * rate * (rate / HP['rhythm_rate']) ** .5 if rate else 0.)
    return out


def chart_value(peaks):
    w = [HP['peak_weight'] ** i for i in range(len(peaks))]
    return float(sum(p * x for p, x in zip(sorted(peaks, reverse=True), w)) / sum(w)) if peaks else 0.


def load_weights(path=None):
    return json.loads(Path(path or Path(__file__).resolve().parents[1] / 'weights/whitebox.json').read_text())


def raw_loads(doc):
    """Tokenizer output -> per axis the start times of its segments and their raw loads."""
    rows = windows(doc); picks = select(rows) if rows else {a: [] for a in AXES}
    starts = {a: [rows[i]['start'] for i in picks[a]] for a in AXES}
    union = sorted({s for v in starts.values() for s in v})
    if not union: return {a: dict(starts=[], loads=[]) for a in AXES}
    values = segment_values(doc, union); at = {s: i for i, s in enumerate(union)}
    return {a: dict(starts=starts[a], loads=[values[a][at[s]] for s in starts[a]]) for a in AXES}


def predict(source, weights=None):
    """AFF text -> five axis levels, CC, and the level of every selected segment."""
    weights = weights or load_weights(); HP.update(weights['model']); out = weights['output']; HP['peak_weight'] = out['peak_weight']
    doc = parse_text(source)
    if doc.errors: raise ValueError('AFF line %s: %s' % (doc.errors[0].get('line', '?'), doc.errors[0]['message']))
    raw = raw_loads(playable(doc))
    level = lambda a, load: out['exchange'][a] * math.log1p(load / out['load_unit'][a])
    axes = {a: level(a, chart_value(raw[a]['loads'])) for a in AXES}
    return dict(axes=axes, cc=sum(out['cc_weight'][a] * axes[a] for a in AXES),
                segments={a: [dict(start_ms=s, level=level(a, x)) for s, x in zip(raw[a]['starts'], raw[a]['loads'])] for a in AXES})
