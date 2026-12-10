"""Canonical judgment times, preserving authored clocks and nonjudgment events."""
from bisect import bisect_left, bisect_right
from collections import defaultdict

ALIGN_MS = 3
MIN_HELD_MS = 16.67


def normalize_judgments(doc):
    """Repair a newly parsed document in place; no transitive 3 ms chaining.

    Unique continuous Arc seams have priority over nearby unrelated events.
    The representative is the lower median of distinct authored timestamps.
    Size-key identity is frozen before repair, never inferred from repaired time.
    """
    refs, arcs = [], []
    for event in doc.events:
        if event['type'] == 'arc':
            event['size_key'] = event['color'] == 3 and event['t'] == event['end']
        props = doc.groups[event['group']].get('property_values', {})
        if props.get('noinput') or not props.get('judgement_remap', {}).get('miss', 'miss').startswith('miss'):
            continue
        if event['type'] in ('tap', 'hold', 'arc', 'flick'):
            refs.append((event, 't'))
            if event['type'] in ('hold', 'arc'):
                refs.append((event, 'end'))
        if event['type'] == 'trace':
            refs.extend((tap, 't') for tap in event.get('arctaps', ()))
        if event['type'] == 'arc' and event['end'] - event['t'] >= MIN_HELD_MS:
            arcs.append(event)
    times = sorted({event[key] for event, key in refs})
    parent = {t: t for t in times}
    members = {t: {t} for t in times}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    starts, ends = defaultdict(list), defaultdict(list)
    for index, event in enumerate(arcs):
        starts[event['group'], event['color'], event['x0'], event['y0']].append((event['t'], index))
        ends[event['group'], event['color'], event['x1'], event['y1']].append((event['end'], index))
    for table in (starts, ends):
        for rows in table.values():
            rows.sort()

    def nearby(table, key, t):
        rows = table.get(key, ())
        a = bisect_left(rows, (t-ALIGN_MS, -1))
        b = bisect_right(rows, (t+ALIGN_MS, len(arcs)))
        return [arcs[i] for _, i in rows[a:b]]

    pairs = []
    for left in arcs:
        key = left['group'], left['color'], left['x1'], left['y1']
        candidates = [r for r in nearby(starts, key, left['end']) if r['t'] > left['t']]
        if len(candidates) != 1:
            continue
        right = candidates[0]
        predecessors = [l for l in nearby(ends, key, right['t']) if l['t'] < right['t']]
        if len(predecessors) == 1:
            pairs.append((left['end'], right['t']))
    for a, b in sorted(pairs):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        joined = members[ra] | members[rb]
        if max(joined)-min(joined) > ALIGN_MS:
            raise ValueError('Continuous Arc seam repairs require a cluster wider than 3 ms')
        keep, drop = min(ra, rb), max(ra, rb)
        parent[drop] = keep
        members[keep] = joined
        del members[drop]
    clusters = []
    for unit in sorted((sorted(v) for v in members.values()), key=lambda v: v[0]):
        if not clusters or max(unit[-1], clusters[-1][-1])-clusters[-1][0] > ALIGN_MS:
            if clusters and unit[0] < clusters[-1][-1]:
                raise ValueError('Continuous Arc seam repairs would reverse judgment order')
            clusters.append(unit)
        else:
            clusters[-1] = sorted(set(clusters[-1]) | set(unit))
    mapping = {t: c[(len(c)-1)//2] for c in clusters for t in c}
    for event, key in refs:
        event['authored_'+key] = event[key]
        event[key] = mapping[event[key]]
    return [dict(times=c, canonical=c[(len(c)-1)//2]) for c in clusters if len(c) > 1]
