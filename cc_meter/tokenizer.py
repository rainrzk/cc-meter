"""Tokenizer: parse -> filter -> select segments. Fixed rules, no parameters.

Filter: keep what is judged and the scroll state that judged notes move with.
1. Notes in noinput groups are never judged: dropped. So are notes in a group whose judgement remap turns a miss
   into something else (not hitting them costs nothing).
2. A trace without arctaps is only a line: dropped. A trace is not an arc: one that carries arctaps stays only to
   give their position. A hold or solid arc shorter than one frame of a 60 Hz screen cannot be judged and is
   dropped, except the white one (colour 3), which is a sky tap of variable width.
3. Timing events are kept for the main group and for groups that still hold judged notes.
4. Scene controls that only change how the track looks are dropped. Those that change what must be hit, where, or
   whether judged notes can be seen are kept (hidegroup, enwidenlanes, enwidencamera), as are camera events.

Segments: 4-second windows every 2 seconds, ranked per axis by a simple count. The counts only choose candidate
segments; none of them is a model input.
power:        judged onsets in the window
positioning:  travel between consecutive onsets plus solid-arc path length
coordination: onsets that happen while another hold or solid arc is being held
reading:      floor<->sky switches between consecutive onsets, and timing changes (ranked separately, 6 + 6)
rhythm:       changes of the interval between consecutive onset times
"""
import copy
import math

NOTES = {'tap', 'hold', 'arc', 'flick'}
MIN_HELD_MS = 1000 / 60     # one frame of a 60 Hz screen: a shorter hold or solid arc cannot be judged


def too_short(e):
    return (e['type'] == 'hold' or (e['type'] == 'arc' and not e['trace'])) and e['end'] - e['t'] < MIN_HELD_MS


def white_tap(e):
    """A too-short white arc is a sky tap whose width is the arc's horizontal span."""
    return e['type'] == 'arc' and too_short(e) and e['color'] == 3
DECORATIVE_CONTROLS = {'trackdisplay', 'trackhide', 'trackshow', 'redline', 'arcahvdebris', 'arcahvdistort'}


def playable(doc):
    kept, groups = [], set()
    for e in doc.events:
        if e['type'] == 'scenecontrol' and e.get('control') in DECORATIVE_CONTROLS:
            continue
        if e['type'] in NOTES:
            props = doc.groups[e['group']].get('property_values', {})
            if props.get('noinput') or not props.get('judgement_remap', {}).get('miss', 'miss').startswith('miss'):
                continue
            if e['type'] == 'arc' and e['trace'] and not e.get('arctaps'):
                continue
            if too_short(e) and not white_tap(e) and not e.get('arctaps'):
                continue
            groups.add(e['group'])
        kept.append(e)
    out = copy.copy(doc)
    out.events = [e for e in kept if not (e['type'] == 'timing' and e['group'] != 0 and e['group'] not in groups)]
    return out


WINDOW, STEP = 4000, 2000
AXES = ['power', 'positioning', 'coordination', 'reading', 'rhythm']
LANE_X = {1: -0.25, 2: 0.25, 3: 0.75, 4: 1.25}


def contacts(doc):
    onsets, sustains, timings = [], [], []
    for e in doc.events:
        g = doc.groups[e['group']].get('property_values', {})
        if g.get('noinput'):
            continue
        t = e['t']
        if e['type'] == 'tap':
            onsets.append((t, LANE_X.get(e['lane'], (e['lane'] - 1) * .5 - .25), 0., 'floor'))
        elif e['type'] == 'flick':
            onsets.append((t, e['x'], e['y'], 'sky' if e['y'] > 0 else 'floor'))
        elif e['type'] == 'hold':
            onsets.append((t, LANE_X.get(e['lane'], (e['lane'] - 1) * .5 - .25), 0., 'floor'))
            sustains.append((t, e['end'], 'hold', 0.))
        elif e['type'] == 'arc':
            span = max(1, e['end'] - t)
            for at in e.get('arctaps', []):
                u = (at['t'] - t) / span
                onsets.append((at['t'], e['x0'] + u * (e['x1'] - e['x0']), e['y0'] + u * (e['y1'] - e['y0']), 'sky'))
            if white_tap(e):   # white arc too short to be held = sky tap of variable width
                onsets.append((t, (e['x0'] + e['x1']) / 2, e['y0'], 'sky'))
            if not e['trace'] and not too_short(e):
                onsets.append((t, e['x0'], e['y0'], 'arc'))
                sustains.append((t, e['end'], 'arc', abs(e['x1'] - e['x0']) + abs(e['y1'] - e['y0'])))
        elif e['type'] == 'timing':
            timings.append(t)
    onsets.sort()
    return onsets, sustains, timings


def windows(doc):
    onsets, sustains, timings = contacts(doc)
    if not onsets:
        return []
    end = max(max(o[0] for o in onsets), max((s[1] for s in sustains), default=0))
    rows = []
    start = 0
    while start < max(end, 1):
        a, b = start, start + WINDOW
        hits = [o for o in onsets if a <= o[0] < b]
        if hits:
            travel = sum(abs(q[1] - p[1]) + abs(q[2] - p[2]) for p, q in zip(hits, hits[1:]))
            for s0, s1, kind, path in sustains:
                if kind == 'arc' and s1 > a and s0 < b:
                    travel += path * (min(s1, b) - max(s0, a)) / max(1, s1 - s0)
            # Discrete hits (not arc starts) landing while any hold or solid arc is held, seams included.
            together = sum(1 for o in hits if o[3] != 'arc' and any(
                s0 <= o[0] <= s1 for s0, s1, kind, _ in sustains if not (kind == 'hold' and s0 == o[0])))
            layer = lambda o: 'floor' if o[3] == 'floor' else 'sky'
            switches = sum(1 for p, q in zip(hits, hits[1:]) if layer(p) != layer(q) and q[0] > p[0])
            times = sorted({o[0] for o in hits})
            gaps = [q - p for p, q in zip(times, times[1:])]
            changes = sum(1 for p, q in zip(gaps, gaps[1:]) if abs(math.log(q / p)) > .12)
            rows.append(dict(start=a, end=b, power=len(hits), positioning=travel, coordination=together,
                             reading_switch=switches, reading_sv=sum(1 for t in timings if a <= t < b),
                             reading=switches + sum(1 for t in timings if a <= t < b), rhythm=changes))
        start += STEP
    return rows


PER_AXIS = 12


def take(rows, key, n):
    """Highest prior first, windows must not overlap in time, no stopping rule."""
    out = []
    # Counts are compared to 9 decimals, so the order does not depend on how a sum of floats happens to round.
    for i in sorted(range(len(rows)), key=lambda i: (-round(rows[i][key], 9), rows[i]['start'])):
        if rows[i][key] <= 0 and out:
            break
        if all(abs(rows[i]['start'] - rows[j]['start']) >= WINDOW for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


def select(rows):
    """Per axis: up to 12 candidate windows. Reading takes 6 by sky/floor switches and 6 by scroll changes."""
    picks = {}
    for axis in AXES:
        if axis == 'reading':
            half = PER_AXIS // 2
            a = take(rows, 'reading_switch', half); b = [i for i in take(rows, 'reading_sv', PER_AXIS) if i not in a]
            chosen = a + b[:PER_AXIS - len(a)]
            if len(chosen) < PER_AXIS:   # few scroll changes: fill with more switch windows
                chosen += [i for i in take(rows, 'reading_switch', PER_AXIS) if i not in chosen][:PER_AXIS - len(chosen)]
            picks[axis] = chosen
        else:
            picks[axis] = take(rows, axis, PER_AXIS)
    return picks
