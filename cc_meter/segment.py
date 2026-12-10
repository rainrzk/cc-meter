"""Fixed, non-learned priors that rank 4-second windows per axis.

They only choose candidate segments; none of these numbers is a model input.
power:        judged onsets in the window
positioning:  spatial travel between consecutive onsets plus solid-arc path length
coordination: onsets that happen while another hold or solid arc is being held
reading:      floor<->sky switches and the magnitude of signed scroll changes
rhythm:       changes of the interval between consecutive onset times
"""
import math
from bisect import bisect_left
from .input_filter import too_short, white_tap
from .geometry import curve_point
WINDOW, STEP = 4000, 2000
AXES = ['power', 'positioning', 'coordination', 'reading', 'rhythm']
LANE_X = {1: -0.25, 2: 0.25, 3: 0.75, 4: 1.25}


def contacts(doc):
    onsets, sustains, timings = [], [], []
    timing_groups = {}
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
        elif e['type'] in ('arc', 'trace'):
            for at in e.get('arctaps', []):
                x, y = curve_point(e, at.get('authored_t',at['t']))
                onsets.append((at['t'], x, y, 'sky'))
            if white_tap(e):   # white arc too short to be held = sky tap of variable width
                onsets.append((t, (e['x0'] + e['x1']) / 2, e['y0'], 'sky'))
            if e['type'] == 'arc' and not too_short(e):
                if not e.get('continuation'): onsets.append((t, e['x0'], e['y0'], 'arc'))   # a smoothed chain is touched once, at its head
                sustains.append((t, e['end'], 'arc', abs(e['x1'] - e['x0']) + abs(e['y1'] - e['y0'])))
        elif e['type'] == 'timing':
            timing_groups.setdefault(e['group'], []).append((t, e['bpm']))
    for changes in timing_groups.values():
        changes.sort()
        for i in range(1,len(changes)):
            t,b=changes[i];previous=changes[i-1][1]
            size=abs(math.log((abs(b)+1)/(abs(previous)+1)))+float((b<0)!=(previous<0))
            if size > .05: timings.append((t,size))
    onsets.sort()
    return onsets, sustains, timings


def windows(doc):
    """Select support using fixed event-window priors."""
    return windows_from(*contacts(doc))


def windows_from(onsets, sustains, timings):
    """Rank support windows without repeatedly scanning the full chart."""
    if not onsets:return []
    end=max(onsets[-1][0],max((s[1] for s in sustains),default=0))
    times=[o[0] for o in onsets];rows=[];start=0
    while start<max(end,1):
        a,b=start,start+WINDOW;start+=STEP
        hits=onsets[bisect_left(times,a):bisect_left(times,b)]
        if not hits:continue
        overlaps=[s for s in sustains if s[1]>=a and s[0]<b]
        travel=0.;switches=0
        for i in range(1,len(hits)):
            p,q=hits[i-1],hits[i];travel+=abs(q[1]-p[1])+abs(q[2]-p[2])
            switches+=((p[3]=='floor')!=(q[3]=='floor')) and q[0]>p[0]
        for s0,s1,kind,path in overlaps:
            if kind=='arc' and s1>a:travel+=path*(min(s1,b)-max(s0,a))/max(1,s1-s0)
        together=0
        for o in hits:
            if o[3]=='arc':continue
            for s0,s1,kind,_ in overlaps:
                if not (kind=='hold' and s0==o[0]) and s0<=o[0]<=s1:
                    together+=1;break
        distinct=sorted({o[0] for o in hits});gaps=[distinct[i]-distinct[i-1] for i in range(1,len(distinct))]
        changes=0
        for i in range(1,len(gaps)):changes+=abs(math.log(gaps[i]/gaps[i-1]))>.12
        sv=sum(size for t,size in timings if a<=t<b)
        rows.append(dict(start=a,end=b,power=len(hits),positioning=travel,coordination=together,
                         reading_switch=switches,reading_sv=sv,reading=switches+sv,rhythm=changes))
    return rows


PER_AXIS = 12


def take(rows, key, n):
    """Highest prior first, non-overlapping; stop after nonpositive scores."""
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


def select(rows, keys=None):
    """Up to 12 non-overlapping windows per axis, including across both Reading priorities.
    `keys` may name another count for an axis (e.g. coordination -> coordination_all)."""
    picks = {}; keys = keys or {}
    for axis in AXES:
        if axis == 'reading':
            a = take(rows, 'reading_switch', PER_AXIS)
            sv_key = keys.get('reading_sv', 'reading_sv')
            b = [i for i in take(rows, sv_key, PER_AXIS) if rows[i][sv_key] > 0]
            chosen = []
            for i in a[:PER_AXIS // 2] + b + a[PER_AXIS // 2:]:
                if any(abs(rows[i]['start'] - rows[j]['start']) < WINDOW for j in chosen):
                    continue
                chosen.append(i)
                if len(chosen) == PER_AXIS:
                    break
            picks[axis] = chosen
        else:
            picks[axis] = take(rows, keys.get(axis, axis), PER_AXIS)
    return picks
