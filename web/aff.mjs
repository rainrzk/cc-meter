/** AFF parser: official syntax plus the ArcCreate additions used by the tokenizer. */
export const AXES = ['Power', 'Positioning', 'Coordination', 'Reading', 'Rhythm'];
const CURVES = ['none','s','b','si','so','sisi','siso','sosi','soso'];
const CONTROLS = ['hidegroup','trackhide','trackshow','trackdisplay','redline','arcahvdistort','arcahvdebris','enwidenlanes','enwidencamera'];
const CONTROL_ALIASES = {enwidenlane:'enwidenlanes'};
const EASINGS = ['l','s','qi','qo','reset'];
const FLAGS = ['noinput','autoplay','nohead','noheightindicator','noshadow','fadingholds'];
const JUDGEMENTS = ['max','perfect','perfectearly','perfectlate','good','goodearly','goodlate','miss','missearly','misslate'];
const SUPPORTED = new Set(['tap','hold','arc','flick','timing','camera','scenecontrol']);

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
    } else if(/^(judgesizex|judgesizey|judgeoffsetx|judgeoffsety|judgeoffsetz)=[+-]?\d+(\.\d+)?$/.test(prop.toLowerCase())) {
      const [name,value]=prop.toLowerCase().split('=');result[name]=Number(value);
    } else if(/^\w+=\w+$/.test(prop.toLowerCase())) {
      const [from,to]=prop.toLowerCase().split('=');
      if(JUDGEMENTS.includes(from) && JUDGEMENTS.includes(to))(result.judgement_remap ??= {})[from]=to;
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
      if(control && !CONTROLS.includes(CONTROL_ALIASES[control] ?? control)){skipped.push(index+1);continue;}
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
      } else if(type==='flick') {
        if(tail || a.length!==5)throw Error('Invalid flick');
        Object.assign(event,{x:numeric(a[1]),y:numeric(a[2]),dx:numeric(a[3]),dy:numeric(a[4])});
      } else if(type==='timing') {
        if(tail || a.length!==3)throw Error('Invalid timing');
        Object.assign(event,{bpm:numeric(a[1]),divisor:numeric(a[2])});
      } else if(type==='camera') {
        if(tail || a.length!==9 || !EASINGS.includes(a[7]))throw Error('Invalid camera');
        Object.assign(event,{translation:a.slice(1,4).map(x=>numeric(x)),rotation:a.slice(4,7).map(x=>numeric(x)),easing:a[7],duration_ms:numeric(a[8],true)});
        if(event.duration_ms<0)throw Error('Negative camera duration');
      } else if(type==='scenecontrol') {
        const name=CONTROL_ALIASES[a[1]] ?? a[1];
        if(!CONTROLS.includes(name)){skipped.push(index+1);continue;}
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
