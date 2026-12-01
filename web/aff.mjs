/** Supported AFF syntax and the frozen event tensor interface. */
export const AXES = ['Execution', 'Positioning', 'Coordination', 'Reading', 'Rhythm'];
const TYPES = ['pad','header','tap','hold','arc','arctap','timing','camera','scenecontrol','end'];
const CURVES = ['none','s','b','si','so','sisi','siso','sosi','soso'];
const CONTROLS = ['none','unknown', ...['hidegroup','trackhide','trackshow','trackdisplay','redline','arcahvdistort','arcahvdebris','enwidenlanes','enwidencamera'].sort()];
const EASINGS = ['none', ...['l','s','qi','qo','reset'].sort()];
const FLAGS = ['noinput','autoplay','nohead','noheightindicator','noshadow','fadingholds'];
const FIELDS = ['time','end','duration','delta','x0','x1','y0','y1','lane','color','bpm','divisor','resolution','width','tx','ty','tz','rx','ry','rz','camera_duration','scene_value','scene_state','group','anglex','angley','trace_r','trace_g','trace_b','carrier_start','carrier_end','audio_offset','density_factor','trace','designant','sfx_present','scope_start','scope_end','in_scope',...FLAGS];
const SCALES = new Float32Array([64,64,1,.1,1,1,1,1,4,3,120,4,1,1,100,100,100,180,180,180,1,1,1,16,1800,1800,255,255,255,64,64,1,1,1,1,1,64,64,1,...FLAGS.map(()=>1)]);
const INDEX = Object.fromEntries(FIELDS.map((f,i)=>[f,i]));
const SUPPORTED = new Set(['tap','hold','arc','timing','camera','scenecontrol']);

function numeric(value, integer=false) {
  const s=String(value).trim();
  if (!s || (integer && !/^[+-]?\d+$/.test(s))) throw Error('Invalid number');
  const n=Number(s);
  if (!Number.isFinite(n) || (integer && !Number.isSafeInteger(n))) throw Error('Invalid number');
  return n;
}

function csv(line) {
  const out=[];let value='',quoted=false;
  for(let i=0;i<line.length;i++) {
    const c=line[i];
    if(c==='"') {
      if(quoted && line[i+1]==='"'){value+='"';i++;}
      else if(quoted || value.length===0) quoted=!quoted;
      else value+=c;
    } else if(c===',' && !quoted){out.push(value.trim());value='';}
    else value+=c;
  }
  out.push(value.trim());return out;
}

function properties(raw) {
  const result={};
  for(const prop of csv(raw).flatMap(p=>p.includes('=')?[p]:p.split('_')).map(p=>p.trim()).filter(Boolean)) {
    if(FLAGS.includes(prop)) result[prop]=true;
    else if(/^(anglex|angley)-?\d+$/.test(prop)) {
      const [,name,value]=prop.match(/^(anglex|angley)(-?\d+)$/);result[name+'_raw']=numeric(value,true);
    } else if(/^tracecol[0-9a-fA-F]{6}$/.test(prop)) {
      result.trace_color_rgb=[0,2,4].map(i=>parseInt(prop.slice(8+i,10+i),16));
    }
  }
  return result;
}

export function parseAFF(source) {
  const header={},groups=[{}],events=[],skipped=[];
  let group=0,body=false;
  for(const [index,line] of source.split(/\r\n|\n|\r/).entries()) {
    const s=line.trim().replace(/^\uFEFF/,'');if(!s || s.startsWith('//'))continue;
    try {
      if(!body) {
        if(s==='-')body=true;
        else if(s.includes(':')){const at=s.indexOf(':');header[s.slice(0,at)]=s.slice(at+1);}
        else throw Error('Invalid header');
        continue;
      }
      if(s.startsWith('timinggroup(') && s.endsWith('){')) {
        if(group)throw Error('Nested timinggroup');
        group=groups.length;groups.push(properties(s.slice(12,-2)));continue;
      }
      if(s==='};') {if(!group)throw Error('Unmatched timinggroup end');group=0;continue;}
      const statement=s.match(/^([A-Za-z_]\w*)/)?.[1] || (s.startsWith('(')?'tap':null);
      if(!SUPPORTED.has(statement) && statement!=='timinggroup'){skipped.push(index+1);continue;}
      const control=s.match(/^scenecontrol\s*\(\s*[^,]*,\s*([^,\s)]+)/)?.[1];
      if(control && !CONTROLS.slice(2).includes(control)){skipped.push(index+1);continue;}
      const match=s.match(/^([a-z]*)\((.*?)\)(.*);$/);
      if(!match)throw Error('Invalid statement');
      const type=match[1] || 'tap',a=csv(match[2]),tail=match[3];
      const event={type,group,t:numeric(a[0],true)};
      if(type==='tap' || type==='hold') {
        if(tail || a.length!==(type==='tap'?2:3))throw Error('Invalid ground event');
        event.lane=numeric(a.at(-1));
        if(type==='hold') {event.end=numeric(a[1],true);if(event.end<event.t)throw Error('Reversed hold');}
      } else if(type==='arc') {
        if(![10,11].includes(a.length) || !['true','false','designant'].includes(a[9]) || !CURVES.slice(1).includes(a[4]))throw Error('Invalid arc');
        Object.assign(event,{end:numeric(a[1],true),x0:numeric(a[2]),x1:numeric(a[3]),curve:a[4],y0:numeric(a[5]),y1:numeric(a[6]),color:numeric(a[7],true),sfx:a[8],trace:a[9]!=='false',arc_kind:a[9],arc_resolution:a.length===11?numeric(a[10]):1,arctaps:[]});
        if(event.arc_resolution<=0 || (event.end<event.t && !event.trace))throw Error('Invalid arc time or resolution');
        if(tail) {
          if(!tail.startsWith('[') || !tail.endsWith(']'))throw Error('Invalid arctap list');
          if(tail.slice(1,-1).replace(/arctap\([^()]*\)/g,'').replaceAll(',','').trim())throw Error('Invalid arctap syntax');
          for(const at of tail.matchAll(/arctap\(([^()]*)\)/g)) {
            const parts=at[1].split(',');if(![1,2].includes(parts.length))throw Error('Invalid arctap width');
            const width=parts.length===2?numeric(parts[1]):1;if(width<=0)throw Error('Invalid arctap width');
            event.arctaps.push({t:numeric(parts[0],true),width});
          }
        }
      } else if(type==='timing') {
        if(tail || a.length!==3)throw Error('Invalid timing');
        Object.assign(event,{bpm:numeric(a[1]),divisor:numeric(a[2])});
      } else if(type==='camera') {
        if(tail || a.length!==9 || !EASINGS.slice(1).includes(a[7]))throw Error('Invalid camera');
        Object.assign(event,{translation:a.slice(1,4).map(x=>numeric(x)),rotation:a.slice(4,7).map(x=>numeric(x)),easing:a[7],duration_ms:numeric(a[8],true)});
        if(event.duration_ms<0)throw Error('Negative camera duration');
      } else if(type==='scenecontrol') {
        const name=a[1];
        if(!CONTROLS.slice(2).includes(name)){skipped.push(index+1);continue;}
        if(tail || a.length!==(['trackhide','trackshow'].includes(name)?2:4))throw Error('Invalid scenecontrol');
        event.control=name;if(a.length===4){event.value=numeric(a[2]);event.state=numeric(a[3],true);}
      } else throw Error('Invalid supported statement');
      events.push(event);
    } catch(error){throw Error(`Line ${index+1}: ${error.message}`);}
  }
  if(!body || group)throw Error('Missing separator or closing timinggroup');
  numeric(header.AudioOffset ?? 0,true);
  return {header,groups,events,skipped};
}

export function tensorize(doc) {
  const expanded=[];
  for(const [order,event] of doc.events.entries()) {
    expanded.push({time:event.t,order,j:-1,event,at:null});
    (event.arctaps || []).forEach((at,j)=>expanded.push({time:at.t,order,j,event,at}));
  }
  expanded.sort((a,b)=>a.time-b.time || a.order-b.order || a.j-b.j);
  const entries=[{kind:'header'},...expanded.map(x=>({...x,kind:x.at?'arctap':x.event.type})),{kind:'end'}];
  const n=entries.length,numbers=new Float32Array(n*90),categories=new BigInt64Array(n*4),positions=new Float32Array(n*3),mask=new Uint8Array(n).fill(1);
  const latest=doc.events.length?doc.events.reduce((v,e)=>Math.max(v,e.end??e.t,e.t),-Infinity)/1000:0;
  let previous=0;
  entries.forEach(({kind,event:e,at},i)=>{
    const put=(name,value)=>{
      const value32=Math.fround(Number(value));if(!Number.isFinite(value32))throw Error('Nonfinite '+name);
      const j=INDEX[name];numbers[i*90+j]=Math.asinh(Math.fround(value32/SCALES[j]));numbers[i*90+45+j]=1;
    };
    categories[i*4]=BigInt(TYPES.indexOf(kind));
    const time=e?(at?at.t:e.t)/1000:kind==='end'?latest:0;
    positions.set([time,i,e?.group??0],i*3);
    put('time',time);put('delta',i>1?time-previous:0);previous=time;put('in_scope',1);
    if(!e){if(kind==='header'){put('audio_offset',Number(doc.header.AudioOffset??0)/1000);put('density_factor',doc.header.TimingPointDensityFactor??1);}return;}
    const props=doc.groups[e.group];put('group',e.group);
    for(const flag of FLAGS)put(flag,Boolean(props[flag]));
    for(const field of ['anglex','angley'])if(field+'_raw' in props)put(field,props[field+'_raw']);
    if(props.trace_color_rgb)props.trace_color_rgb.forEach((v,j)=>put(['trace_r','trace_g','trace_b'][j],v));
    if('lane' in e)put('lane',e.lane);
    if('end' in e){put('end',e.end/1000);put('duration',(e.end-e.t)/1000);}
    if(e.type==='arc') {
      for(const name of ['x0','x1','y0','y1','color'])put(name,e[name]);
      put('resolution',e.arc_resolution);put('trace',e.trace);put('designant',e.arc_kind==='designant');put('sfx_present',!['none',''].includes(e.sfx));
      categories[i*4+1]=BigInt(CURVES.indexOf(e.curve));
      if(at){put('width',at.width);put('carrier_start',e.t/1000);put('carrier_end',e.end/1000);}
    }
    if(e.type==='timing'){put('bpm',e.bpm);put('divisor',e.divisor);}
    if(e.type==='camera') {
      [...e.translation,...e.rotation].forEach((v,j)=>put(['tx','ty','tz','rx','ry','rz'][j],v));
      put('camera_duration',e.duration_ms/1000);categories[i*4+3]=BigInt(EASINGS.indexOf(e.easing));
    }
    if(e.type==='scenecontrol') {
      categories[i*4+2]=BigInt(CONTROLS.indexOf(e.control));
      if('value' in e)put('scene_value',e.value);if('state' in e)put('scene_state',e.state);
    }
  });
  return {n,numbers,categories,positions,mask};
}
