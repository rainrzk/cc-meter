# Dataset

**D = (X, G, Y_CC)**: chart inputs, a weighted comparison graph, and CC labels.

Each split file has three JSON lines:

1. CC by chart ID; `null` means no CC label.
2. Axis comparisons within each chart: `{chart: [[axis_a, axis_b, votes, relation], ...]}`.
3. Chart comparisons on each axis: `{axis: [[chart_a, chart_b, votes, relation], ...]}`.

`relation` is `>` or `=`. Equality is strict: its target difference is zero,
with no tolerance. Both relations belong to the same graph and participate in
weighted comparison accuracy. Conflicting relations remain separate weighted
rows. No edge-origin fields or source-dependent weights exist in the dataset.

The repository contains `train.txt`, `validation.txt`, `test.txt` and
`benchmark.txt`. A comparison belongs to a split when both endpoints belong to
it. Graph relations are materialized before the split files are written.
`benchmark.txt` is the fixed 30-chart evaluation set used for the model results
in the README. AFF chart files are obtained separately from the linked datasets.
