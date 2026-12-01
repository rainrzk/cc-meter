import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import torch
from cc_meter.model import CCMeter
from cc_meter.schedule import configure_stage, calibrate_head, train


class ScheduleTests(unittest.TestCase):
    def test_stage_transition_keeps_optimizer_moments_and_freezes_other_modules(self):
        model=CCMeter(width=16,latents=4,layers=1,heads=2)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        parameter=next(model.axes.heads[0].parameters())
        configure_stage(model)
        parameter.sum().backward();optimizer.step()
        state=optimizer.state[parameter]['exp_avg'].clone()
        configure_stage(model,0)
        torch.testing.assert_close(optimizer.state[parameter]['exp_avg'],state)
        self.assertTrue(parameter.requires_grad)
        self.assertFalse(any(p.requires_grad for p in model.axes.encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.cc.parameters()))
        self.assertTrue(all(not p.requires_grad for head in model.axes.heads[1:] for p in head.parameters()))
        self.assertFalse(model.axes.encoder.training)

    def test_exact_calibration_only_clears_replaced_cc_moments(self):
        model=CCMeter(width=16,latents=4,layers=1,heads=2)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        head_parameter=next(model.axes.heads[0].parameters())
        (head_parameter.sum()+model.cc.raw_weights.sum()+model.cc.bias).backward()
        optimizer.step()
        original=optimizer.state[head_parameter]['exp_avg'].clone()
        predictions={str(i):dict(axes=[float(i+j+1) for j in range(5)],cc=0.) for i in range(10)}
        charts={c:dict(cc=float(i+5)) for i,c in enumerate(predictions)}
        result,_=calibrate_head(model,optimizer,predictions,list(charts),charts,{c:1. for c in charts},1)
        self.assertTrue(result['five_axis_parameters_unchanged'])
        torch.testing.assert_close(optimizer.state[head_parameter]['exp_avg'],original)
        self.assertTrue(all(p not in optimizer.state for p in model.cc.parameters()))

    def test_one_complete_cycle_uses_only_supplied_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name,events in [('a','(100,1);'),('b','(100,1);\n(200,2);'),('c','(300,3);')]:
                (root/(name+'.aff')).write_text('AudioOffset:0\n-\ntiming(0,120,4);\n'+events)
            manifest=dict(charts=[dict(id='a',path='a.aff',cc=5.),dict(id='b',path='b.aff',cc=6.),
                                  dict(id='c',path='c.aff')],
                          graphs=[dict(annotator_id='reviewer',edges=[
                              dict(left='b::execution',right='a::execution',relation='higher')])])
            (root/'manifest.json').write_text(json.dumps(manifest))
            model=CCMeter(width=16,latents=4,layers=1,heads=2)
            torch.save(dict(config=model.config,state=model.state_dict()),root/'initial.pt')
            with contextlib.redirect_stdout(io.StringIO()):
                result=train(root/'manifest.json',root/'output',root/'initial.pt','cpu',1,1,1)
            audit=json.loads((root/'output/supervision.json').read_text())
            self.assertEqual(audit['cc_targets'],2);self.assertEqual(audit['graph_terms'],1)
            self.assertEqual(audit['no_targets'],1);self.assertEqual(audit['unknown_relation_targets'],0)
            self.assertEqual(set(result),{'a','b','c'})
            state=json.loads((root/'output/state.json').read_text())
            self.assertEqual(state['status'],'complete')
            history=json.loads((root/'output/history.json').read_text())
            self.assertEqual(sum(row['phase']=='axis' for row in history),5)
            self.assertTrue((root/'output/final-calibration.json').exists())


if __name__ == '__main__':
    unittest.main()

