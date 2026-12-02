import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {parseAFF} from '../web/aff.mjs';
import {playable,predict,AXIS_IDS} from '../web/whitebox.mjs';

const weights=JSON.parse(fs.readFileSync(new URL('../weights/whitebox.json',import.meta.url)));
const example=JSON.parse(fs.readFileSync(new URL('./example.json',import.meta.url)));

test('extensions are skipped without dropping supported events',()=>{
  const doc=parseAFF('AudioOffset:0\n-\nbgcreate(0,anything);\nscenecontrol(0,bgalpha,invalid);\n(0,1);\n');
  assert.equal(doc.events.length,1);assert.equal(doc.skipped.length,2);
});
test('ArcCreate additions are read',()=>{
  const doc=parseAFF('AudioOffset:0\n-\nflick(0,0.5,0,1,0);\nscenecontrol(0,enwidenlane,500,1);\ntiminggroup(judgesizex=2.00,max=miss,miss=max,name=a){\n(0,1);\n};\ntiminggroup(noinput_anglex900_tracecol123abc){\narc(0,100,0,1,s,0,1,3,none,false,2)[arctap(50,1.5)];\n};\n');
  assert.equal(doc.events[0].type,'flick');assert.equal(doc.events[1].control,'enwidenlanes');
  assert.equal(doc.groups[1].judgesizex,2);assert.deepEqual(doc.groups[1].judgement_remap,{max:'miss',miss:'max'});
  assert.deepEqual(doc.groups[2].trace_color_rgb,[18,58,188]);assert.equal(doc.events[3].arctaps[0].width,1.5);
});
test('invalid supported syntax raises an error',()=>{
  assert.throws(()=>parseAFF('AudioOffset:0\n-\narc(10,0,0,1,s,0,1,0,none,false);'),/Invalid arc/);
  assert.throws(()=>parseAFF('AudioOffset:0\n-\n(0,NaN);'),/Invalid number/);
});
test('the filter keeps only what is judged and what judged notes move with',()=>{
  const doc=playable(parseAFF('AudioOffset:0\n-\ntiming(0,120,4);\n(0,1);\nhold(100,105,2);\narc(200,200,0,1,s,1,1,0,none,false);\narc(300,300,0,1,s,1,1,3,none,false);\narc(400,900,0,1,s,1,1,0,none,true);\narc(400,900,0,1,s,1,1,0,none,true)[arctap(500)];\nscenecontrol(0,trackdisplay,1,255);\nscenecontrol(0,hidegroup,0,1);\ncamera(0,0,0,0,0,0,0,l,100);\ntiminggroup(noinput){\ntiming(0,120,4);\n(0,1);\n};\ntiminggroup(max=miss,miss=max){\ntiming(0,120,4);\n(0,1);\n};\n'));
  assert.deepEqual(doc.events.map(e=>e.type),['timing','tap','arc','arc','scenecontrol','camera']);
  assert.equal(doc.events[2].color,3);assert.equal(doc.events[3].arctaps.length,1);assert.equal(doc.events[4].control,'hidegroup');
});
test('the white-box matches the Python reference',()=>{
  const result=predict(example.source,weights);
  AXIS_IDS.forEach((a,i)=>assert(Math.abs(result.axes[i]-example.axes[a])<1e-9,a));
  assert(Math.abs(result.cc-example.cc)<1e-9);
  for(const a of AXIS_IDS)assert.deepEqual(result.segments[a].map(s=>s.start_ms),example.segments[a]);
});
