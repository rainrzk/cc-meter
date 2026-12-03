"""Score predictions: python3 tools/score.py output.txt data/test.txt
output.txt has one line per chart: id cc power positioning coordination reading rhythm.
Prints CC MAE, chart comparison accuracy (line 3) and axis comparison accuracy (line 2), counting each vote."""
import json, sys

AXES = ['power', 'positioning', 'coordination', 'reading', 'rhythm']


def read_output(path):
    out = {}
    for line in open(path):
        if line.strip():
            cid, *values = line.split()
            out[cid] = dict(zip(['cc'] + AXES, map(float, values)))
    return out


def accuracy(pairs):
    total = sum(n for _, n in pairs)
    return sum(n for right, n in pairs if right) / total if total else float('nan')


def score(output, test):
    cc, inside, across = (json.loads(line) for line in open(test) if line.strip())
    out = read_output(output)
    missing = sorted(set(cc) - set(out))
    if missing: sys.exit(f'missing charts: {missing[:5]}')
    mae = sum(abs(out[c]['cc'] - v) for c, v in cc.items()) / len(cc)
    chart = accuracy([(out[a][axis] > out[b][axis], n) for axis, rows in across.items() for a, b, n, rel in rows if rel == '>'])
    axis = accuracy([(out[c][a] > out[c][b], n) for c, rows in inside.items() for a, b, n, rel in rows if rel == '>'])
    return mae, chart, axis


if __name__ == '__main__':
    mae, chart, axis = score(sys.argv[1], sys.argv[2])
    print(f'CC MAE {mae:.3f}')
    print(f'Chart comparison accuracy {chart:.1%}')
    print(f'Axis comparison accuracy {axis:.1%}')
