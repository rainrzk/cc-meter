![Whitebox Model architecture](assets/architecture.svg)

[Browser demo](https://rainrzk.github.io/cc-meter/)

## Problem

Given [`data/train.txt`](data/train.txt), predict the CC and five axes of every chart in [`data/test.txt`](data/test.txt).

Each file has three JSON lines:

```python
cc = {chart: value_or_null}
within = {chart: [[axis_a, axis_b, votes, relation], ...]}
across = {axis: [[chart_a, chart_b, votes, relation], ...]}
```

The comparison dictionaries form one weighted graph. `relation` is `">"` or `"="`;
equality is exact, and contradictory comparisons retain their weights. Relations
crossing dataset splits are excluded.

Output, one line per chart:

```text
id cc power positioning coordination reading rhythm
```

Score: `python3 tools/score.py output.txt data/test.txt`.

## Weights

[Whitebox Model (35 parameters)](cc_meter/weights.json)

| CC MAE | Chart comparison accuracy | Axis comparison accuracy |
| --- | --- | --- |
| 0.2380 | 71.91% | 65.75% |

These results use the fixed 30-chart benchmark. The model has 30 fitted axis-curve
coefficients and five fitted CC coefficients shared by both branches. Hyperparameters are excluded from the parameter count.

The low-difficulty and high-difficulty branches share parsing, filtering,
support selection and event loads. The low branch measures mean support load;
the high branch measures peak load. Both use compact scalar formulas:

```text
axis[b, i] = scale[b, i] * log(1 + load[b, i] / unit[b, i]) ** exponent[b, i]
c[b]      = sum(weight[i] * axis[b, i])
high_mix  = sigmoid(c[low] + c[high] - 2 * 10.0)
axis[i]   = (1 - high_mix) * axis[low, i] + high_mix * axis[high, i]
CC        = sum(weight[i] * axis[i])
```

Branch weights depend on the two predicted CC values. Input labels are never
used for prediction. CC uses the same five dimensions that are displayed.

Support windows are four seconds long, with starts two seconds apart. Each axis
selects at most twelve non-overlapping windows. Reading checks overlap across
both its layer-change and scroll-change priorities. Scroll support uses the
magnitude and direction of actual speed changes; redundant timing statements
add no selection weight.

Reading follows each hand's discrete target changes, entries into crossed hand
order, and switches between tapping and sustained Arc operation. Remaining
crossed does not add repeated crossing costs. Arc continuations also update
crossing state. Hand positions follow the authored Arc curve. Simultaneous
operations form one responsibility set per hand; repeating the same set does
not create artificial handoffs. Simultaneous Arc starts match distinct ended predecessors;
still-active Arcs cannot serve as predecessors.

Coordination includes sustained parallel Hold/Arc occupancy, including static
contacts. A continuous Arc seam does not create additional simultaneous contacts.

Arc and Trace are separate types immediately after parsing. Judgment times align
within 3 ms; control-event clocks remain authored. Filtering preserves exact
zero-duration size keys and the minimum Hold/Arc duration of 16.67 ms.

```sh
python3 -m pip install .
python3 -m cc_meter chart.aff --details
python3 -m unittest discover -s tests
python3 tools/check_release.py
```

Across 1,994 charts, measured inference has a 0.019-second median and a
0.364-second maximum. NumPy is the only runtime dependency.

## Browser

The browser runs the same Python sources and weights through a self-hosted
[Pyodide](https://pyodide.org/) worker. Charts and cover images stay in the
browser. The runtime loads once; subsequent predictions reuse it. The build
records the model's source hashes in `model.json` and verifies the model archive
before loading it.

```sh
npm ci --ignore-scripts
npm run build
npm run dev
```

Open `http://127.0.0.1:8769/`. To check browser/Python parity:

```sh
npx playwright install chromium
npm run test:browser
```

GitHub Actions runs the source tests and browser parity checks before deploying
the same build to Pages on each push to `main`.

## Datasets

- https://github.com/HarumiEna/Arcaea-AFF
- https://github.com/TechnicalVessel/Arcaea-Chart-List

## Parser references

- https://github.com/Arcaea-Infinity/ArcaeaChartRender
- https://github.com/feightwywx/arcfutil
- https://github.com/Arcthesia/ArcCreate/wiki/Timing-groups
- https://github.com/Tempestissiman/ArcadeScenecontrol

## Annotation Contributors

rzk, fff, lyrsta, ayrc, や, xxuurruuii
