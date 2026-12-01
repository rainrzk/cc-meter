import test from 'node:test';
import assert from 'node:assert/strict';
import {parseAFF,tensorize} from '../web/aff.mjs';

test('extensions are skipped without dropping supported events',()=>{
  const doc=parseAFF('AudioOffset:0\n-\nbgcreate(0,anything);\nscenecontrol(0,bgalpha,invalid);\n(0,1);\n');
  assert.equal(doc.events.length,1);assert.equal(doc.skipped.length,2);
  assert.equal(tensorize(doc).n,3);
});
test('resolution, arctaps and timinggroup properties survive encoding',()=>{
  const doc=parseAFF('AudioOffset:0\n-\ntiminggroup(noinput_anglex900_tracecol123abc){\narc(0,100,0,1,s,0,1,3,none,false,2)[arctap(50,1.5)];\n};\n');
  const tensors=tensorize(doc);
  assert.equal(tensors.n,4);assert.equal(doc.events[0].arc_resolution,2);
  assert.deepEqual(doc.groups[1].trace_color_rgb,[18,58,188]);
  assert.equal(tensors.categories[2*4],5n);
  assert.equal(tensors.positions[2*3+2],1);
});
test('invalid supported syntax raises an error',()=>{
  assert.throws(()=>parseAFF('AudioOffset:0\n-\narc(10,0,0,1,s,0,1,0,none,false);'),/Invalid arc/);
  assert.throws(()=>parseAFF('AudioOffset:0\n-\n(0,NaN);'),/Invalid number/);
});
test('reversed traces and zero-duration events are retained',()=>{
  const doc=parseAFF('AudioOffset:0\n-\narc(10,0,0,1,s,0,1,0,none,true);\nhold(20,20,2);\n');
  assert.equal(doc.events.length,2);assert.equal(tensorize(doc).n,4);
});
