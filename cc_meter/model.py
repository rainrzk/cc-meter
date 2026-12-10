"""Compact whitebox model: shared loads, two axis maps, and CC-based branch weights."""
import bisect, json, math
from pathlib import Path
from .input_filter import too_short, white_tap
from .segment import AXES
from .tokenizer import tokenize
from .geometry import curve_point, ease, X_EASE, Y_EASE
from collections import Counter
import numpy as np

WINDOW = 4000
LANE_W = .5
SCHEMA = 'whitebox-v1'
SV_FLOOR = .05                  # smaller scroll changes are not noticed


def lane_x(lane): return (lane - 1) * LANE_W - .25


def extract(doc, HP):
    hits, holds, arcs, timing = [], [], [], {}
    for e in doc.events:
        t, g = e['t'], e['group']
        if e['type'] == 'tap': hits.append(dict(t=t, x=lane_x(e['lane']), y=0., kind='floor', w=LANE_W, g=g))
        elif e['type'] == 'flick': hits.append(dict(t=t, x=e['x'], y=e['y'], kind='sky' if e['y'] > 0 else 'floor', w=HP['sky_width'], g=g))
        elif e['type'] == 'hold':
            hits.append(dict(t=t, x=lane_x(e['lane']), y=0., kind='floor', w=LANE_W, g=g)); holds.append((t, e['end'], lane_x(e['lane'])))
        elif e['type'] in ('arc', 'trace'):
            for at in e.get('arctaps', []):
                x, y = curve_point(e, at.get('authored_t',at['t']))
                hits.append(dict(t=at['t'], x=x, y=y, kind='sky', w=HP['sky_width'] * at.get('width', 1.), g=g))
            if white_tap(e):
                # A white arc too short to be held is a sky tap of variable width: its width is the arc's horizontal span.
                hits.append(dict(t=t, x=(e['x0'] + e['x1']) / 2, y=e['y0'], kind='sky', w=max(.05, abs(e['x1'] - e['x0'])), g=g))
            if e['type'] == 'arc' and not too_short(e):
                arc = dict(t0=t, t1=e['end'], x0=e['x0'], y0=e['y0'], x1=e['x1'], y1=e['y1'], color=e['color'], curve=e['curve'])
                arcs.append(arc); hits.append(dict(t=t, x=e['x0'], y=e['y0'], kind='arc', w=HP['sky_width'], g=g, arc=arc))
        elif e['type'] == 'timing': timing.setdefault(g, []).append((t, e['bpm']))
    # An arc piece that starts when another piece of the same colour ends (or within the short time an arc may be
    # let go without breaking) is the same finger still down, not a new hit. A jump in place still counts as movement.
    # Match a simultaneous start group before adding any of its successors.
    pending = {}
    ordered = sorted(arcs, key=lambda a: (a['t0'], a['t1']))
    begin = 0
    while begin < len(ordered):
        end = begin + 1; t = ordered[begin]['t0']
        while end < len(ordered) and ordered[end]['t0'] == t: end += 1
        for color in pending:
            pending[color] = [p for p in pending[color] if p['t1'] >= t - HP['arc_grace'] * 1000]
        for i in range(begin, end):
            a = ordered[i]; pool = pending.get(a['color'], [])
            eligible = [j for j, p in enumerate(pool) if p['t1'] <= t]
            a['joint'] = bool(eligible)
            if eligible:
                j = min(eligible, key=lambda j: abs(pool[j]['x1']-a['x0']) + .5*abs(pool[j]['y1']-a['y0']))
                pool.pop(j)
        for i in range(begin, end):
            a = ordered[i]; pending.setdefault(a['color'], []).append(a)
        begin = end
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
    c = arc.get('curve', 's')
    return arc['x0'] + ease(X_EASE[c], u) * (arc['x1'] - arc['x0']), arc['y0'] + ease(Y_EASE[c], u) * (arc['y1'] - arc['y0'])


def arc_velocity(arc, HP):
    d = max(HP['min_arc_time'], (arc['t1'] - arc['t0']) / 1000)
    return (arc['x1'] - arc['x0']) / d, (arc['y1'] - arc['y0']) / d


class Scroll:
    """Scroll speed as the player sees it: the mean bpm over a short stretch, so stutter timings (0 / huge, frame by frame) read as their average."""
    def __init__(self, timing, hits, HP):
        self.window = HP['sv_window'] * 1000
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
        w = self.window
        return (self.integral(g, t) - self.integral(g, t - w)) / w


def parallel_contacts(holds, arcs):
    """Continuous parallel occupancy, integrated on a fixed 250 ms grid."""
    spans = [(a, b) for a, b, _ in holds] + [(a['t0'], a['t1']) for a in arcs]
    if not spans: return []
    step = 250.; end = max(b for a,b in spans); n = max(1, math.ceil(end / step))
    delta = np.zeros(n+1)
    for a,b in spans:
        # Sample cell midpoints with (start, end] occupancy.
        left = max(0, math.floor(a/step-.5)+1); right = min(n, math.floor(b/step-.5)+1)
        if left < right: delta[left] += 1.; delta[right] -= 1.
    count = np.cumsum(delta[:-1]); active = np.flatnonzero(count > 1)
    return [(float((i+.5)*step), float((count[i]-1)*step/1000)) for i in active]


def events(doc, HP):
    """Per-axis list of (time_ms, load) and the grouped hits used for the per-segment entropy terms."""
    hits, holds, arcs, timing = extract(doc, HP)
    out = {k: [] for k in ['burst', 'stamina', 'positioning', 'coordination', 'reading', 'rhythm']}
    out['coordination'].extend(parallel_contacts(holds, arcs))
    scroll = Scroll(timing, hits, HP)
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
    crossed = False; role = [None, None]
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
        # Compare each hand's simultaneous responsibility set once per group.
        roles = [2 if moving(h) is not None else 0 for h in (0,1)]
        for x,h,_ in assigned:
            roles[h] |= 2 if x['kind'] == 'arc' else 1
        for h in (0,1):
            if roles[h]:
                if role[h] is not None and roles[h] != role[h]:
                    out['reading'].append((t, HP['entropy_gain']))
                role[h] = roles[h]
        m = max(1, len(fresh)); power = 0.
        for x, h, previous in assigned:
            px, py = hand_pos(h, t) if previous is None or x['kind'] != 'arc' else (previous['x1'], previous['y1'])
            dt = max(HP['min_dt'], (t - last[h]) / 1000) if last[h] is not None else HP['first_dt']
            d = abs(x['x'] - px) + abs(x['y'] - py); other = 1 - h
            if not (x['kind'] == 'arc' and x['arc']['joint']):
                power += (1 / dt) * (1 + HP['jack_gain'] * math.exp(-d / (HP['jack_width'] * LANE_W)))
                # Reading follows each hand's discrete targets in player coordinates.
                out['reading'].append((t, (abs(x['x'] - px) + .5 * abs(x['y'] - py)) / dt))
            reach = max(0., -.5 - x['x'], x['x'] - 1.5) + max(0., x['y'] - 1.)
            out['positioning'].append((t, math.log2(1 + d / x['w']) / dt * (1 + HP['boundary_gain'] * reach / LANE_W)))
            if x['kind'] == 'arc':
                a = x['arc']; v = arc_velocity(a, HP); path = abs(a['x1'] - a['x0']) + abs(a['y1'] - a['y0']); dur = max(HP['min_arc_time'], (a['t1'] - a['t0']) / 1000)
                out['positioning'].append((t, math.log2(1 + path / x['w']) / dur))                       # following the arc
                if previous is not None and abs(previous['t1'] - t) <= 1 and d < .05:                      # turn at a joint
                    pv = arc_velocity(previous, HP); dv = abs(v[0] - pv[0]) + abs(v[1] - pv[1])
                    out['positioning'].append((t, math.log2(1 + dv * HP['turn_time'] / x['w']) / HP['turn_time']))
                partner = moving(other)
                if partner is not None and not (other in starting and other < h):                         # two arcs moving differently (once per pair)
                    ov = arc_velocity(partner, HP); out['coordination'].append((t, (abs(v[0] - ov[0]) + abs(v[1] - ov[1])) / LANE_W))
            else:
                held = sum(HP['same_hand_hold'] if (hx < .5) == (h == 0) else 1. for h0, h1, hx in holds if h0 < t < h1)
                load = held / dt
                partner = moving(other)
                if partner is not None:
                    ov = arc_velocity(partner, HP); load += (1 + (abs(ov[0]) + abs(ov[1])) / LANE_W / HP['arc_speed_unit']) / dt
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
        lx, _ = hand_pos(0, t); rx, _ = hand_pos(1, t)
        if lx > rx and not crossed: out['reading'].append((t, HP['entropy_gain']))
        crossed = lx > rx
        if not fresh:
            continue                                   # Arc joints add no press or rhythm onset.
        value = power / m * m ** HP['chord_power']
        out['burst'].append((t, value)); out['stamina'].append((t, value))
        y = float(np.mean([x['y'] for x in fresh])); cx = float(np.mean([x['x'] for x in fresh]))
        if prev_t is not None:
            dt = max(HP['min_dt'], (t - prev_t) / 1000)
            typical = float(np.median(recent)) if recent else dt; rate = (1 / typical / HP['rhythm_rate']) ** .5
            if prev_dt is not None:
                r = dt / prev_dt; log2r = math.log2(r)
                out['rhythm'].append((t, rate * abs(math.log(r)) * (HP['ratio_floor'] + abs(log2r - round(log2r)))))
            if recent and dt > HP['rest_factor'] * typical:
                out['rhythm'].append((t, rate * min(HP['rest_cap'], math.log(dt / typical))))
            summary.append((t, dt, cx - prev_y[0], y - prev_y[1])); recent = (recent + [dt])[-8:]; prev_dt = dt
        prev_t, prev_y = t, (cx, y)
    return out, summary


def accumulate(rows, HP, half_life=None):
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


def time_mean(pair, starts, HP, half_life=None):
    times, load = pair
    beta = math.log(2) / half_life if half_life else -math.log(HP['decay'])
    area = np.zeros(len(times))
    if len(times) > 1:
        area[1:] = np.cumsum(load[:-1] * (-np.expm1(-beta * np.diff(times) / 1000)) / beta)
    def integral(t):
        i = np.searchsorted(times, t, side='right') - 1
        if i < 0: return 0.
        return area[i] + load[i] * (-math.expm1(-beta * (t - times[i]) / 1000)) / beta
    return [(integral(t + WINDOW) - integral(t)) / (WINDOW / 1000) for t in starts]


def segment_values(doc, starts, HP, include_mean=False):
    """Raw (uncalibrated) value of each axis in each 4-second window starting at `starts`."""
    ev, summary = events(doc, HP)
    burst = accumulate(ev['burst'], HP, HP['burst_half_life']); stamina = accumulate(ev['stamina'], HP, HP['stamina_half_life'])
    series = dict(positioning=accumulate(ev['positioning'], HP), coordination=accumulate(ev['coordination'], HP), reading=accumulate(ev['reading'], HP), rhythm=accumulate(ev['rhythm'], HP))
    times = np.array([s[0] for s in summary], float)
    def peak(pair, a):
        t, v = pair; i, j = np.searchsorted(t, a), np.searchsorted(t, a + WINDOW)
        return float(v[i:j].max()) if j > i else 0.
    out = {k: [] for k in AXES}
    means = None
    if include_mean:
        means = {axis: time_mean(pair, starts, HP) for axis, pair in series.items()}
        b = time_mean(burst, starts, HP, HP['burst_half_life'])
        s = time_mean(stamina, starts, HP, HP['stamina_half_life'])
        means['power'] = [x + HP['stamina_weight'] * y for x, y in zip(b, s)]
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
    if include_mean:
        for i, a in enumerate(starts):
            means['reading'][i] += out['reading'][i] - peak(series['reading'], a)
            means['rhythm'][i] += out['rhythm'][i] - peak(series['rhythm'], a)
        return dict(peak=out, mean=means)
    return out


def chart_value(peaks, HP):
    w = [HP['peak_weight'] ** i for i in range(len(peaks))]
    return float(sum(p * x for p, x in zip(sorted(peaks, reverse=True), w)) / sum(w)) if peaks else 0.


def parameter_count(weights):
    return sum(len(values) for name in ('low', 'high') for values in weights['parameters'][name].values()) + len(weights['parameters']['cc_weight'])


def load_weights(path=None):
    weights = json.loads(Path(path or Path(__file__).with_name('weights.json')).read_text())
    if weights.get('schema') != SCHEMA or set(weights['parameters']) != {'low', 'high', 'cc_weight'}:
        raise ValueError('Expected whitebox model configuration')
    for name in ('low', 'high'):
        branch = weights['parameters'][name]
        if set(branch) != {'scale', 'unit', 'exponent'}:
            raise ValueError('Expected three scalar maps per axis')
        for values in branch.values():
            if set(values) != set(AXES) or not all(math.isfinite(v) and v > 0 for v in values.values()):
                raise ValueError('Axis parameters must be finite and positive')
    hp = weights['hyperparameters']
    if set(weights['parameters']['cc_weight']) != set(AXES) or not all(math.isfinite(v) and v >= 0 for v in weights['parameters']['cc_weight'].values()) or abs(sum(weights['parameters']['cc_weight'].values()) - 1) > 1e-12:
        raise ValueError('CC weights must be nonnegative and sum to one')
    if hp['mixing_temperature'] <= 0 or not math.isfinite(hp['mixing_temperature']):
        raise ValueError('Mixing temperature must be positive')
    return weights


def axis_level(parameters, axis, load):
    return parameters['scale'][axis] * math.log1p(max(0., load) / parameters['unit'][axis]) ** parameters['exponent'][axis]


def readout(loads, weights):
    hp = weights['hyperparameters']; branches = {}
    for name in ('low', 'high'):
        axes = {a: axis_level(weights['parameters'][name], a, loads[name][a]) for a in AXES}
        branches[name] = dict(axes=axes, cc=sum(weights['parameters']['cc_weight'][a] * axes[a] for a in AXES))
    z = (branches['low']['cc'] + branches['high']['cc'] - 2 * hp['mixing_center']) / hp['mixing_temperature']
    high_weight = .5 * (1 + math.tanh(z / 2))
    axes = {a: (1 - high_weight) * branches['low']['axes'][a] + high_weight * branches['high']['axes'][a] for a in AXES}
    return dict(model=SCHEMA, parameters=parameter_count(weights), calibrated=True, axes=axes,
                cc=sum(weights['parameters']['cc_weight'][a] * axes[a] for a in AXES), branches=branches,
                branch_weights=dict(low=1-high_weight, high=high_weight))


def evaluate_tokens(tokens, weights=None):
    weights = weights or load_weights(); hp = weights['hyperparameters']; event = dict(hp['event'], peak_weight=hp['peak_weight'])
    starts = tokens['starts']; union = tokens['union']; at = {s:i for i,s in enumerate(union)}
    values = segment_values(tokens['document'], union, event, include_mean=True)
    loads = {}
    for branch in ('low', 'high'):
        values_for_branch = values[hp['aggregation'][branch]]
        loads[branch] = {a: chart_value([values_for_branch[a][at[s]] for s in starts[a]], event) for a in AXES}
    result = readout(loads, weights)
    result['segments'] = {}
    for a in AXES:
        rows = []
        for start in starts[a]:
            level = 0.
            for branch in ('low', 'high'):
                raw = values[hp['aggregation'][branch]][a][at[start]]
                level += result['branch_weights'][branch] * axis_level(weights['parameters'][branch], a, raw)
            rows.append(dict(start_ms=start, level=level))
        result['segments'][a] = rows
    return result


def predict(source, weights=None):
    return evaluate_tokens(tokenize(source), weights)
