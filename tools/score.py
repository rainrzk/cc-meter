"""Score CC and every weighted graph relation; equality is exact."""
import json
import math
from pathlib import Path
import sys

AXES = ['power', 'positioning', 'coordination', 'reading', 'rhythm']


def read_output(path):
    out = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        cid, *raw = line.split()
        if cid in out or len(raw) != 6:
            raise ValueError(f'Invalid or duplicate prediction on line {number}')
        values = list(map(float, raw))
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f'Non-finite prediction on line {number}')
        out[cid] = dict(zip(['cc'] + AXES, values))
    return out


def average(pairs):
    total = sum(n for _, n in pairs)
    return sum(value * n for value, n in pairs) / total if total else None


def evaluate(output, labels):
    cc, inside, across = [json.loads(line) for line in Path(labels).read_text().splitlines() if line.strip()]
    out = read_output(output)
    required = set(cc) | set(inside) | {c for rows in across.values() for a, b, _, _ in rows for c in (a, b)}
    missing = sorted(required - set(out))
    if missing:
        raise ValueError(f'Missing charts: {missing[:5]}')
    chart, axis = [], []
    for a, rows in across.items():
        for l, r, votes, relation in rows:
            gap = out[l][a] - out[r][a]
            if relation not in ('>','='):
                raise ValueError(f'Unknown relation: {relation}')
            chart.append((gap>0 if relation=='>' else gap==0, votes))
    for cid, rows in inside.items():
        for l, r, votes, relation in rows:
            gap = out[cid][l] - out[cid][r]
            if relation not in ('>','='):
                raise ValueError(f'Unknown relation: {relation}')
            axis.append((gap>0 if relation=='>' else gap==0, votes))
    errors = [(abs(out[c]['cc'] - value), 1) for c, value in cc.items() if value is not None]
    return dict(cc_charts=len(errors), cc_mae=average(errors), chart_accuracy=average(chart),
                axis_accuracy=average(axis),chart_votes=sum(n for _, n in chart),
                axis_votes=sum(n for _, n in axis))


def score(output, test):
    """Compatibility tuple for existing callers."""
    result = evaluate(output, test)
    return result['cc_mae'], result['chart_accuracy'], result['axis_accuracy']


if __name__ == '__main__':
    try:
        print(json.dumps(evaluate(sys.argv[1], sys.argv[2]), indent=2, allow_nan=False))
    except (ValueError, IndexError) as error:
        raise SystemExit(str(error)) from error
