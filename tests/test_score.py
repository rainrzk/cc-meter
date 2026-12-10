"""Scoring contract checks with synthetic labels."""
import json
from pathlib import Path
import tempfile
import unittest
from tools.score import evaluate, read_output


class Scoring(unittest.TestCase):
    def test_missing_cc_and_exact_equality(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            predictions = root / 'predictions.txt'
            predictions.write_text('a 10 3 1 1 1 1\nb 11 2 1 1 1 1\n')
            labels = root / 'labels.txt'
            labels.write_text('\n'.join(json.dumps(v) for v in (
                {'a': None, 'b': 10.5}, {'a': [['power', 'positioning', 1, '>']]},
                {'power': [['a', 'b', 2, '=']]})))
            r = evaluate(predictions, labels)
            self.assertEqual(r['cc_charts'], 1)
            self.assertEqual(r['cc_mae'], .5)
            self.assertEqual(r['chart_accuracy'],0.)
            self.assertEqual(r['axis_accuracy'], 1.)
            self.assertEqual(r['chart_votes'],2)
            predictions.write_text('a 10 2 1 1 1 1\nb 11 2 1 1 1 1\n')
            self.assertEqual(evaluate(predictions,labels)['chart_accuracy'],1.)
            predictions.write_text('a 10 2.000000000001 1 1 1 1\nb 11 2 1 1 1 1\n')
            self.assertEqual(evaluate(predictions,labels)['chart_accuracy'],0.)

    def test_nonfinite_and_duplicate_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions.txt'
            for text in ['a nan 1 1 1 1 1\n', 'a 1 1 1 1 1 1\na 1 1 1 1 1 1\n']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_output(path)
