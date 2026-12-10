"""Input invariants and the active whitebox arithmetic interface."""
import copy,json,tempfile,unittest
from pathlib import Path
from cc_meter import predict,tokenize,load_weights,evaluate_tokens
from cc_meter.parser import parse_text,parse_file,require_valid
from cc_meter.input_filter import filter_input,white_tap,too_short
from cc_meter.model import extract,events,arc_at
from cc_meter.segment import AXES,contacts,windows


def chart(body):return 'AudioOffset:0\n-\ntiming(0,120,4);\n'+body


class Arithmetic(unittest.TestCase):
    def test_zero_and_visual_only_input_are_zero(self):
        for source in (chart(''),chart('arc(0,1000,0,1,s,0,1,3,none,true);\n')):
            r=predict(source);self.assertEqual(r['cc'],0.);self.assertEqual(sum(r['axes'].values()),0.)

    def test_cc_uses_the_displayed_dimensions(self):
        source=chart('(100,1);\n(250,3);\n(400,2);\n(500,4);\n')
        weights=load_weights();a=predict(source,weights);w=weights['parameters']['cc_weight']
        self.assertAlmostEqual(a['cc'],sum(a['axes'][axis]*w[axis] for axis in AXES))
        self.assertAlmostEqual(a['cc'],sum(a['branch_weights'][branch]*a['branches'][branch]['cc'] for branch in ('low','high')))
        for axis in AXES:
            self.assertAlmostEqual(a['axes'][axis],sum(a['branch_weights'][branch]*a['branches'][branch]['axes'][axis] for branch in ('low','high')))
        changed=copy.deepcopy(weights)
        for branch in ('low','high'):changed['parameters'][branch]['scale']['power']*=2
        b=predict(source,changed)
        for branch in ('low','high'):self.assertAlmostEqual(b['branches'][branch]['axes']['power'],2*a['branches'][branch]['axes']['power'])
        self.assertEqual(predict(source,weights),a)

    def test_parser_arc_trace_types_remain_disjoint(self):
        fixtures=json.loads((Path(__file__).parent/'input-fixtures.json').read_text())
        for fixture in fixtures:
            doc=require_valid(parse_text(fixture['source']))
            for e in doc.events:
                self.assertNotIn('trace',e)
                if e['type']=='arc':self.assertNotIn('arctaps',e)
                elif e['type']=='trace':self.assertIn('arctaps',e)

    def test_trace_color_does_not_affect_arctap_difficulty(self):
        values=[]
        for color in (0,1,3):
            source=chart(f'arc(0,1000,0,1,s,0,1,{color},none,true)[arctap(500)];\n')
            values.append(predict(source))
        self.assertEqual(values[0],values[1]);self.assertEqual(values[0],values[2])

    def test_duplicate_arc_filter_keeps_independent_trace_carrier(self):
        source=chart('arc(0,1000,0,1,s,1,1,0,none,false);\narc(0,1000,0,1,s,1,1,0,none,false)[arctap(500)];\n')
        doc=parse_text(source);before=copy.deepcopy(doc);filtered=filter_input(doc)
        self.assertEqual([e['type'] for e in filtered.events],['timing','arc','trace'])
        hits,holds,arcs,timing=extract(filtered,load_weights()['hyperparameters']['event'])
        self.assertEqual(len(arcs),1);self.assertEqual(sum(h['kind']=='sky' for h in hits),1);self.assertEqual(doc,before)

    def test_alignment_moves_judgment_time_but_preserves_arctap_position(self):
        doc=parse_text(chart('(500,1);\narc(0,1000,0,1,s,0,1,0,none,true)[arctap(503)];\n'))
        hits=extract(filter_input(doc),load_weights()['hyperparameters']['event'])[0];tap=next(h for h in hits if h['kind']=='sky')
        self.assertEqual((tap['t'],tap['x'],tap['y']),(500,.503,.503))
        onset=next(o for o in contacts(filter_input(doc))[0] if o[3]=='sky');self.assertEqual(onset,(500,.503,.503,'sky'))

    def test_three_ms_alignment_is_bounded_and_excludes_controls(self):
        doc=parse_text(chart('(100,1);\n(103,2);\n(106,3);\ntiming(101,240,4);\ncamera(102,0,0,0,0,0,0,l,100);\n'))
        self.assertEqual([e['t'] for e in doc.events[1:]],[100,100,106,101,102])

    def test_redundant_timing_statements_do_not_change_support(self):
        body=''.join(f'({t},{1+(t//100)%4});\n' for t in range(100,20000,100))
        repeated=body+''.join(f'timing({t},120,4);\n' for t in range(200,20000,200))
        a=tokenize(chart(body));b=tokenize(chart(repeated))
        self.assertEqual(a['starts'],b['starts'])

    def test_sv_support_tracks_magnitude_and_direction(self):
        def strength(bpm):
            doc=filter_input(parse_text(chart(f'(100,1);\ntiming(1000,{bpm},4);\n(1500,4);\n')))
            return windows(doc)[0]['reading_sv']
        self.assertEqual(strength(120),0.)
        self.assertGreater(strength(480),strength(150))
        self.assertGreater(strength(-120),strength(120))

    def test_visual_sv_has_no_physical_or_rhythm_branch_load(self):
        body=''.join(f'({t},{1+(t//100)%4});\n' for t in range(100,10000,100))
        a=predict(chart(body));b=predict(chart(body+'timing(2000,-480,4);\ntiming(4000,120,4);\n'))
        for branch in ('low','high'):
            for axis in ('power','positioning','coordination','rhythm'):
                self.assertEqual(a['branches'][branch]['axes'][axis],b['branches'][branch]['axes'][axis])
            self.assertGreater(b['branches'][branch]['axes']['reading'],a['branches'][branch]['axes']['reading'])

    def test_seam_alignment(self):
        doc=parse_text(chart('arc(0,102,0,.5,s,1,1,0,none,false);\narc(105,200,.5,1,s,1,1,0,none,false);\n'))
        self.assertEqual(doc.events[1]['end'],doc.events[2]['t'])

    def test_overlapping_same_color_arcs_are_separate_onsets(self):
        source=chart('arc(100,1000,0,0,s,1,1,0,none,false);\narc(500,1500,1,1,s,1,1,0,none,false);\n')
        arcs=extract(filter_input(parse_text(source)),load_weights()['hyperparameters']['event'])[2]
        self.assertEqual([a['joint'] for a in arcs],[False,False])

    def test_aligned_arc_seam_is_still_a_continuation(self):
        source=chart('arc(100,1000,0,.5,s,1,1,0,none,false);\narc(1003,1500,.5,1,s,1,1,0,none,false);\n')
        arcs=extract(filter_input(parse_text(source)),load_weights()['hyperparameters']['event'])[2]
        self.assertEqual([a['joint'] for a in arcs],[False,True])

    def test_simultaneous_arc_seams_do_not_create_new_onsets(self):
        body=''
        for start,end in ((0,100),(100,200)):
            for x in (0,1):body+=f'arc({start},{end},{x},{x},s,1,1,0,none,false);\n'
        arcs=extract(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[2]
        self.assertEqual([a['joint'] for a in arcs],[False,False,True,True])

    def test_parallel_arc_cannot_hide_an_ended_predecessor(self):
        body='arc(0,300,1,1,s,1,1,0,none,false);\narc(0,100,0,0,s,1,1,0,none,false);\narc(100,200,0,0,s,1,1,0,none,false);\n'
        arcs=extract(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[2]
        self.assertTrue(arcs[-1]['joint'])

    def test_a_predecessor_only_supplies_one_continuation(self):
        body='arc(0,100,0,0,s,1,1,0,none,false);\narc(100,200,0,0,s,1,1,0,none,false);\narc(100,200,1,1,s,1,1,0,none,false);\n'
        arcs=extract(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[2]
        self.assertEqual([a['joint'] for a in arcs],[False,True,False])

    def test_alternating_stationary_hands_do_not_create_target_motion(self):
        body=''
        for i in range(20):
            t=100+i*100
            body+=(f'({t},1);\n' if i%2==0 else f'arc({t},{t},1.25,1.25,s,1,1,0,none,true)[arctap({t})];\n')
        rows=events(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[0]['reading']
        self.assertAlmostEqual(sum(v for t,v in rows if t>=300),0.,places=12)

    def test_hand_target_motion_and_role_changes_contribute_reading(self):
        hp=load_weights()['hyperparameters']['event']
        def reading(body):
            return sum(v for _,v in events(filter_input(parse_text(chart(body))),hp)[0]['reading'])
        static='(100,1);\n(300,1);\n(600,1);\n'
        moving='(100,1);\n(300,2);\n(600,1);\n'
        roles='(100,1);\narc(300,500,-.25,-.25,s,0,0,0,none,false);\n(600,1);\n'
        self.assertGreater(reading(moving),reading(static))
        self.assertGreater(reading(roles),reading(static))

    def test_remaining_crossed_does_not_repeat_entry_cost(self):
        body='arc(100,3000,1,1,s,1,1,0,none,false);\narc(100,3000,0,0,s,1,1,1,none,false);\n'
        for t in (300,500,700):
            body+=f'arc({t},{t},1,1,s,1,1,0,none,true)[arctap({t})];\n'
        rows=events(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[0]['reading']
        self.assertEqual(sum(v for t,v in rows if t>=500),0.)

    def test_hand_positions_follow_authored_arc_curve(self):
        doc=filter_input(parse_text(chart('arc(0,1000,0,1,si,0,1,0,none,false);\n')))
        arc=extract(doc,load_weights()['hyperparameters']['event'])[2][0]
        x,y=arc_at(arc,500)
        self.assertAlmostEqual(x,2**-.5)
        self.assertAlmostEqual(y,.5)
        self.assertEqual(arc_at(arc,-100),(0.,0.))
        self.assertEqual(arc_at(arc,1100),(1.,1.))

    def test_repeated_simultaneous_roles_do_not_create_handoffs(self):
        body='arc(0,2000,1.25,1.25,s,0,0,1,none,false);\n'
        for t in (100,500,900):
            body+=f'arc({t},{t+150},-.25,-.25,s,0,0,0,none,false);\n({t},1);\n'
        rows=events(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[0]['reading']
        self.assertEqual(sum(v for t,v in rows if t>=500),0.)

    def test_arc_continuations_still_observe_crossing_entries(self):
        body=''
        for color,points in ((0,(0,.5,1,1,1)),(1,(1,.5,0,0,0))):
            for i in range(4):body+=f'arc({i*100},{(i+1)*100},{points[i]},{points[i+1]},s,1,1,{color},none,false);\n'
        rows=events(filter_input(parse_text(chart(body))),load_weights()['hyperparameters']['event'])[0]['reading']
        self.assertGreater(sum(v for t,v in rows if t==200),0.)
        self.assertEqual(sum(v for t,v in rows if t==300),0.)

    def test_static_parallel_lns_contribute_coordination(self):
        hp=load_weights()['hyperparameters']['event']
        def coordination(body):
            return sum(v for _,v in events(filter_input(parse_text(chart(body))),hp)[0]['coordination'])
        one='hold(100,2100,1);\n'
        two=one+'hold(100,2100,4);\n'
        three=two+'hold(100,2100,2);\n'
        self.assertEqual(coordination(one),0.)
        self.assertGreater(coordination(two),coordination(one))
        self.assertGreater(coordination(three),coordination(two))
        arcs='arc(100,2100,0,0,s,1,1,0,none,false);\narc(100,2100,1,1,s,1,1,1,none,false);\n'
        self.assertGreater(coordination(arcs),0.)

    def test_parallel_occupancy_does_not_count_continuations_twice(self):
        hp=load_weights()['hyperparameters']['event']
        whole='';pieces=''
        for color,x in ((0,0),(1,1)):
            whole+=f'arc(100,2100,{x},{x},s,1,1,{color},none,false);\n'
            for start,end in ((100,700),(700,1300),(1300,2100)):
                pieces+=f'arc({start},{end},{x},{x},s,1,1,{color},none,false);\n'
        a=events(filter_input(parse_text(chart(whole))),hp)[0]['coordination']
        b=events(filter_input(parse_text(chart(pieces))),hp)[0]['coordination']
        self.assertEqual([(t,v) for t,v in a if v],[(t,v) for t,v in b if v])

    def test_size_key_is_authored_zero_ms_only(self):
        doc=parse_text(chart('arc(100,100,0,1,s,1,1,3,none,false);\narc(200,201,0,1,s,1,1,3,none,false);\narc(300,300,0,1,s,1,1,3,none,true);\n'))
        self.assertEqual([white_tap(e) for e in doc.events[1:]],[True,False,False])
        self.assertEqual(len(filter_input(doc).events),2)
        self.assertTrue(too_short(dict(type='hold',t=0,end=1000/60)));self.assertFalse(too_short(dict(type='hold',t=0,end=16.67)))

    def test_source_file_document_and_tokens_match_without_mutation(self):
        source=chart('(100,1);\narc(200,600,0,1,s,1,1,1,none,false)[arctap(400)];\n').replace('\n','\r\n')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'chart.aff';path.write_bytes(source.encode());doc=parse_file(path);before=copy.deepcopy(doc)
            results=[predict(source),predict(path),predict(doc),evaluate_tokens(tokenize(doc))]
            self.assertTrue(all(r==results[0] for r in results));self.assertEqual(doc,before);self.assertEqual(doc.lossless_text(),source)

    def test_malformed_input_is_rejected(self):
        for source in ('AudioOffset:bad\n-\n',chart('hold(100,0,1);\n')):
            with self.assertRaises(ValueError):predict(source)


if __name__=='__main__':unittest.main()
