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
