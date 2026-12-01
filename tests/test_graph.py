import unittest
import torch
from cc_meter.graph import aggregate, loss


class GraphTests(unittest.TestCase):
    def test_latest_vote_and_consensus(self):
        first = dict(left='a::reading', right='b::reading', relation='higher')
        reverse = dict(left='b::reading', right='a::reading', relation='higher')
        graphs = [dict(annotator_id='reviewer-a', edges=[first, reverse]),
                  dict(annotator_id='reviewer-b', edges=[reverse]),
                  dict(annotator_id='reviewer-c', edges=[first])]
        result = aggregate(graphs, {'a': {}, 'b': {}})
        self.assertEqual(len(result), 2)
        self.assertEqual({r['left']: r['weight'] for r in result}, {'a': 1, 'b': 2})

    def test_revision_mismatch_is_rejected(self):
        edge = dict(left='a::reading', right='a::rhythm', relation='higher', chart_hashes={'a': 'old'})
        with self.assertRaises(ValueError):
            aggregate([dict(annotator_id='reviewer', edges=[edge])], {'a': {'sha256': 'new'}})

    def test_loss_direction_and_similarity(self):
        a, b = torch.tensor(7.), torch.tensor(4.)
        self.assertLess(float(loss(a, b, 'higher', False)), float(loss(b, a, 'higher', False)))
        self.assertEqual(float(loss(a, a, 'similar', True)), 0.)


if __name__ == '__main__':
    unittest.main()
