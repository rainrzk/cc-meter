import json, unittest
from pathlib import Path
from cc_meter import predict
from cc_meter.parser import parse_text
from cc_meter.tokenizer import playable

EXAMPLE = json.loads((Path(__file__).parent / 'example.json').read_text())


class WhiteBox(unittest.TestCase):
    def test_reference(self):
        result = predict(EXAMPLE['source'])
        for axis, value in EXAMPLE['axes'].items():
            self.assertAlmostEqual(result['axes'][axis], value, places=9)
        self.assertAlmostEqual(result['cc'], EXAMPLE['cc'], places=9)
        self.assertAlmostEqual(result['cc'], sum(result['axes'].values()) / 5, delta=1.5)

    def test_filter(self):
        doc = playable(parse_text('AudioOffset:0\n-\ntiming(0,120,4);\n(0,1);\nhold(100,105,2);\narc(200,200,0,1,s,1,1,0,none,false);\n'
                                  'arc(300,300,0,1,s,1,1,3,none,false);\narc(400,900,0,1,s,1,1,0,none,true);\n'
                                  'arc(400,900,0,1,s,1,1,0,none,true)[arctap(500)];\nscenecontrol(0,trackdisplay,1,255);\n'
                                  'timinggroup(noinput){\ntiming(0,120,4);\n(0,1);\n};\n'))
        self.assertEqual([e['type'] for e in doc.events], ['timing', 'tap', 'arc', 'arc'])

    def test_malformed_chart_is_an_error(self):
        with self.assertRaises(ValueError):
            predict('AudioOffset:0\n-\narc(10,0,0,1,s,0,1,0,none,false);\n')


if __name__ == '__main__':
    unittest.main()
