"""Encode supported AFF events into versioned, identity-free tensors."""
from pathlib import Path
import hashlib, math
import numpy as np
from .parser import parse_file,parse_text,CURVES,SCENE_CONTROLS,CAMERA_EASINGS

VERSION='aff-events-v1'
AXES=['execution','positioning','coordination','reading','rhythm']
TYPES=['pad','header','tap','hold','arc','arctap','timing','camera','scenecontrol','end']
CONTROLS=['none','unknown']+sorted(SCENE_CONTROLS)
EASINGS=['none']+sorted(CAMERA_EASINGS)
FLAGS=['noinput','autoplay','nohead','noheightindicator','noshadow','fadingholds']
NUMERIC=['time','end','duration','delta','x0','x1','y0','y1','lane','color','bpm','divisor',
 'resolution','width','tx','ty','tz','rx','ry','rz','camera_duration','scene_value','scene_state',
 'group','anglex','angley','trace_r','trace_g','trace_b','carrier_start','carrier_end',
 'audio_offset','density_factor','trace','designant','sfx_present','scope_start','scope_end','in_scope']+FLAGS
SCALES=np.array([64,64,1,.1,1,1,1,1,4,3,120,4,1,1,100,100,100,180,180,180,1,1,1,16,1800,1800,255,255,255,64,64,1,1,1,1,1,64,64,1]+[1]*len(FLAGS),np.float32)
NI={name:i for i,name in enumerate(NUMERIC)}
assert len(SCALES)==len(NUMERIC)

def tensorize(doc,scope=None):
    if doc.errors:raise ValueError('AFF parse errors: '+str(doc.errors[:3]))
    expanded=[]
    for order,e in enumerate(doc.events):
        if e.get('unsupported') or e['type'] not in TYPES:raise ValueError('Unsupported event '+str(e.get('type')))
        if e.get('semantic_extension'):raise ValueError('Unmodelled scenecontrol '+str(e.get('control')))
        expanded.append((e['t'],order,-1,e,None))
        for j,at in enumerate(e.get('arctaps',[])):expanded.append((at['t'],order,j,e,at))
    expanded.sort(key=lambda x:(x[0],x[1],x[2]))
    entries=[('header',None,None)]+[(('arctap' if at else e['type']),e,at) for _,_,_,e,at in expanded]+[('end',None,None)]
    n=len(entries);values=np.zeros((n,len(NUMERIC)),np.float32);present=np.zeros_like(values)
    cat=np.zeros((n,4),np.int64);positions=np.zeros((n,3),np.float32)
    latest=max((max(e.get('end',e['t']),e['t']) for e in doc.events),default=0)/1000.
    previous=0.
    for i,(kind,e,at) in enumerate(entries):
        cat[i,0]=TYPES.index(kind)
        def put(name,value):
            value=float(value)
            if not math.isfinite(value):raise ValueError('Nonfinite '+name)
            values[i,NI[name]]=value;present[i,NI[name]]=1
        time=(at['t'] if at else e['t'])/1000. if e else latest if kind=='end' else 0.
        positions[i]=[time,i,0 if e is None else e['group']]
        put('time',time);put('delta',time-previous if i>1 else 0.);previous=time
        put('in_scope',scope is None or (scope[0]<=time*1000<scope[1]) or (at is None and e is not None and e.get('end',e['t'])>scope[0] and e['t']<scope[1]))
        if e is None:
            if kind=='header':
                put('audio_offset',float(doc.header.get('AudioOffset',0))/1000)
                put('density_factor',doc.header.get('TimingPointDensityFactor',1))
                if scope is not None:put('scope_start',scope[0]/1000);put('scope_end',scope[1]/1000)
            continue
        group=doc.groups[e['group']];props=group.get('property_values',{})
        if props.get('extensions'):raise ValueError('Unsupported group properties: '+str(props['extensions']))
        put('group',e['group'])
        for flag in FLAGS:put(flag,bool(props.get(flag,False)))
        for field in ['anglex','angley']:
            if field+'_raw' in props:put(field,props[field+'_raw'])
        if 'trace_color_rgb' in props:
            for name,value in zip(['trace_r','trace_g','trace_b'],props['trace_color_rgb']):put(name,value)
        if 'lane' in e:put('lane',e['lane'])
        if 'end' in e:
            put('end',e['end']/1000);put('duration',(e['end']-e['t'])/1000)
        if e['type']=='arc':
            for name in ['x0','x1','y0','y1','color']:put(name,e[name])
            put('resolution',e['arc_resolution']);put('trace',e['trace']);put('designant',e['arc_kind']=='designant');put('sfx_present',e['sfx'] not in ['none',''])
            cat[i,1]=CURVES.index(e['curve'])
            if at:
                put('width',at['width']);put('carrier_start',e['t']/1000);put('carrier_end',e['end']/1000)
        if e['type']=='timing':put('bpm',e['bpm']);put('divisor',e['divisor'])
        if e['type']=='camera':
            for name,value in zip(['tx','ty','tz','rx','ry','rz'],e['translation']+e['rotation']):put(name,value)
            put('camera_duration',e['duration_ms']/1000);cat[i,3]=EASINGS.index(e['easing'])
        if e['type']=='scenecontrol':
            cat[i,2]=CONTROLS.index(e['control'])
            if 'value' in e:put('scene_value',e['value'])
            if 'state' in e:put('scene_state',e['state'])
    # Invertible common numerical conditioning; no per-axis input selection.
    numbers=np.concatenate([np.arcsinh(values/SCALES),present],axis=1).astype(np.float32)
    assert n==len(doc.events)+sum(len(e.get('arctaps',[])) for e in doc.events)+2
    assert np.isfinite(numbers).all() and np.isfinite(positions).all()
    return dict(numbers=numbers,categories=cat,positions=positions)
