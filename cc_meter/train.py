"""Cyclic whole-chart training from user-supplied AFF and ordinal graphs.

Usage: python -m cc_meter.train manifest.json output_dir [--initial weights.pt]

The manifest contains ``charts`` and ``graphs``. Each chart has ``id``,
``path`` (relative to the manifest), optional ``family``, optional ``sha256``,
and optional ``cc``. Graphs use the schema in cc_meter.graph. No dataset is
bundled. Metrics describe training fit, not held-out generalization.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def pack(ids, cache, device):
    length = max(len(cache[i]['numbers']) for i in ids)
    batch = len(ids)
    numbers = np.zeros((batch, length, 90), np.float32)
    categories = np.zeros((batch, length, 4), np.int64)
    positions = np.zeros((batch, length, 3), np.float32)
    mask = np.zeros((batch, length), bool)
    for row, chart in enumerate(ids):
        values = cache[chart]; n = len(values['numbers'])
        numbers[row, :n] = values['numbers']
        categories[row, :n] = values['categories']
        positions[row, :n] = values['positions']
        mask[row, :n] = True
    return [torch.from_numpy(v).to(device) for v in (numbers, categories, positions, mask)]


def chunks(ids, cache, budget=16384):
    current = []; longest = 0
    for chart in sorted(ids, key=lambda i: len(cache[i]['numbers'])):
        length = len(cache[chart]['numbers'])
        if current and (len(current)+1)*max(longest, length) > budget:
            yield current; current = []; longest = 0
        current.append(chart); longest = max(longest, length)
    if current:
        yield current


def train(manifest, output, initial=None, device=None, cycles=6, joint_epochs=6, axis_epochs=3):
    from .schedule import train as run
    return run(manifest, output, initial, device, cycles, joint_epochs, axis_epochs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--cycles', type=int, default=6)
    parser.add_argument('--joint-epochs', type=int, default=6)
    parser.add_argument('--axis-epochs', type=int, default=3)
    parser.add_argument('--device', choices=['cpu','mps','cuda'])
    args = parser.parse_args()
    if min(args.cycles, args.joint_epochs, args.axis_epochs) < 1:
        parser.error('Stage lengths must be positive')
    train(args.manifest, args.output, args.initial, args.device, args.cycles, args.joint_epochs, args.axis_epochs)
