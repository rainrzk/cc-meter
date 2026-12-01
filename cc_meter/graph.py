"""Independent ordinal graphs with explicit consensus aggregation."""
from collections import defaultdict
import torch
from .events import AXES


def aggregate(graphs, charts):
    """Accept the latest vote per identity and unordered endpoint pair.

    A node is ``chart_id::axis``. Edges contain ``left``, ``right``,
    ``relation`` (higher/similar), and optional ``chart_hashes``. Same-chart
    edges compare axes; cross-chart edges compare the same axis. Supporting
    identities add weight. Opposing opinions remain separate loss terms.
    No numerical strength or margin label is accepted.
    """
    seen = set()
    consensus = defaultdict(int)
    for graph in graphs:
        identity = graph['annotator_id']
        if identity in seen:
            raise ValueError('Repeated identity graph')
        seen.add(identity)
        latest = {}
        for edge in graph['edges']:
            nodes = []
            for endpoint in (edge['left'], edge['right']):
                chart, axis = endpoint.rsplit('::', 1)
                if chart not in charts or axis not in AXES:
                    raise ValueError('Unknown graph node')
                nodes.append((chart, AXES.index(axis)))
            (left, a), (right, b) = nodes
            if not ((left == right and a != b) or (left != right and a == b)):
                raise ValueError('Unsupported comparison endpoints')
            if any(key in edge for key in ('strength', 'margin', 'gap')):
                raise ValueError('Only ordinal or similarity labels are supported')
            for chart, digest in edge.get('chart_hashes', {}).items():
                if chart not in charts or charts[chart]['sha256'] != digest:
                    raise ValueError('Graph source version does not match the chart')
            relation = edge['relation']
            if relation not in {'higher', 'similar'}:
                raise ValueError('Unknown relation')
            pair = tuple(sorted(nodes))
            ordered = pair if relation == 'similar' else tuple(nodes)
            latest[pair] = (*ordered, relation)
        for record in latest.values():
            consensus[record] += 1
    return [dict(left=left, a=a, right=right, b=b, kind=kind, weight=weight,
                 relative=left == right)
            for ((left, a), (right, b), kind), weight in sorted(consensus.items())]


def loss(left, right, kind, relative):
    gap = (left.clamp_min(1e-6).log() - right.clamp_min(1e-6).log()) / .1 if relative else left-right
    if kind == 'higher':
        return torch.nn.functional.softplus(-gap)
    if kind == 'similar':
        return .5 * gap.square()
    raise ValueError('Unknown relation')
