"""Checks for the two scalar rule sets and their shared CC readout."""
import copy,math,unittest
import numpy as np
from cc_meter.model import load_weights,parameter_count,readout,time_mean
from cc_meter.segment import AXES

class DualWhitebox(unittest.TestCase):
    def test_reading_priorities_do_not_double_cover_time(self):
        from cc_meter.segment import select, WINDOW
        rows=[]
        for start,layer,scroll in [(0,10,0),(2000,0,10),(4000,9,0)]:
            row=dict.fromkeys(AXES,1);row.update(start=start,reading_switch=layer,reading_sv=scroll);rows.append(row)
        chosen=select(rows)['reading']
        self.assertEqual([rows[i]['start'] for i in chosen],[0,4000])
        for i in chosen:
            for j in chosen:
                if i != j:self.assertGreaterEqual(abs(rows[i]['start']-rows[j]['start']),WINDOW)

    def test_count_excludes_hyperparameters(self):
        weights=load_weights();self.assertEqual(parameter_count(weights),35)
        weights['hyperparameters']['unused_numeric_setting']=123
        self.assertEqual(parameter_count(weights),35)

    def test_branch_weight_uses_both_cc_predictions(self):
        weights=load_weights();hp=weights['hyperparameters'];hp['mixing_center']=10.
        for name in ('low','high'):
            branch=weights['parameters'][name]
            for axis in AXES:branch['scale'][axis]=branch['unit'][axis]=branch['exponent'][axis]=1.
        def result(low,high):
            return readout({'low':dict.fromkeys(AXES,math.expm1(low)),'high':dict.fromkeys(AXES,math.expm1(high))},weights)
        self.assertAlmostEqual(result(10,10)['branch_weights']['high'],.5)
        self.assertGreater(result(11,10)['branch_weights']['high'],.5)
        self.assertGreater(result(10,11)['branch_weights']['high'],.5)
        self.assertLess(result(9,10)['branch_weights']['high'],.5)
        self.assertLess(result(10,9)['branch_weights']['high'],.5)
        self.assertAlmostEqual(result(9,11)['branch_weights']['high'],.5)

    def test_mean_is_time_weighted_between_events(self):
        hp={'decay':.5};actual=time_mean((np.array([0.]),np.array([1.])),[0],hp)[0]
        expected=(1-.5**4)/(4*math.log(2))
        self.assertAlmostEqual(actual,expected)
        self.assertEqual(time_mean((np.array([]),np.array([])),[0],hp),[0.])

if __name__=='__main__':unittest.main()
