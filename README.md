![CC meter architecture](assets/architecture.svg)

## Problem

Given [`data/train.txt`](data/train.txt), predict the CC and five axes of every chart in [`data/test.txt`](data/test.txt).

Each file has three JSON lines: CC by chart id; axis comparisons inside each chart; chart comparisons on each axis. A comparison is `[a, b, votes, ">" | "="]`.

Output, one line per test chart:

```
id cc power positioning coordination reading rhythm
```

Score: `python3 tools/score.py output.txt data/test.txt`.

## Weights

[White-box](weights/whitebox.json) (16 parameters)

| CC MAE | Chart comparison accuracy | Axis comparison accuracy |
|---|---|---|
| 0.29 | 64% | 66% |

Black-box

| CC MAE | Chart comparison accuracy | Axis comparison accuracy |
|---|---|---|
| | | |

## Datasets

- https://github.com/HarumiEna/Arcaea-AFF
- https://github.com/TechnicalVessel/Arcaea-Chart-List
- https://rainrzk.com/art/arccreate/

## Parser references

- https://github.com/Arcaea-Infinity/ArcaeaChartRender
- https://github.com/feightwywx/arcfutil
- https://github.com/Arcthesia/ArcCreate/wiki/Timing-groups
- https://github.com/Tempestissiman/ArcadeScenecontrol

## Annotation Contributors

rzk, fff, lyrsta, ayrc, や, xxuurruuii
