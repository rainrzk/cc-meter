"""Read-only AFF parser covering the pinned 7.0 chart corpus.
Syntax parsing is independent of feature coverage, labels and native-client import validation.

Only allowlisted statements enter events. Unsupported lines are recorded in
Document.skipped, without interpreting their payload or changing the source.
Malformed supported statements remain errors; no chart writer is included.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import math
from pathlib import Path
import re

CURVES = ("none", "s", "b", "si", "so", "sisi", "siso", "sosi", "soso")
SCENE_CONTROLS = {'hidegroup','trackhide','trackshow','trackdisplay','redline',
                  'arcahvdistort','arcahvdebris','enwidenlanes','enwidencamera'}
CAMERA_EASINGS = {'l','s','qi','qo','reset'}
STATEMENTS = frozenset({'tap', 'hold', 'arc', 'flick', 'timing', 'camera', 'scenecontrol'})
CONTROL_ALIASES = {'enwidenlane': 'enwidenlanes'}   # ArcadeZero spelling
JUDGEMENTS = {'max','perfect','perfectearly','perfectlate','good','goodearly','goodlate','miss','missearly','misslate'}
# ArcCreate group properties that only change how notes are drawn.
VISUAL_PROPERTIES = {'noclip','noarccap','noconnection','light','conflict','ignoremirror','name','arcresolution'}
INPUT_POLICY = 'typed-aff-judgment-times-v6'


def property_values(properties):
    """Decode known flags; retain every original token, including extensions."""
    result = {}
    for prop in properties:
        if prop in {'noinput','autoplay','nohead','noheightindicator','noshadow','fadingholds'}:
            result[prop] = True
        elif match := re.fullmatch(r'(anglex|angley)(-?\d+)',prop):
            result[match[1]+'_raw'] = int(match[2])
        elif match := re.fullmatch(r'tracecol([0-9a-fA-F]{6})',prop):
            result['trace_color_rgb'] = [int(match[1][i:i+2],16) for i in (0,2,4)]
        elif match := re.fullmatch(r'(anglex|angley|judgesizex|judgesizey|judgeoffsetx|judgeoffsety|judgeoffsetz)=([+-]?\d+(?:\.\d+)?)',prop.lower()):
            # ArcCreate spelling. Angles written this way are kept apart from the native integer form.
            result[match[1]+('_arccreate' if match[1].startswith('angle') else '')] = float(match[2])
        elif (match := re.fullmatch(r'(\w+)=(\w+)',prop.lower())) and match[1] in JUDGEMENTS and match[2] in JUDGEMENTS:
            result.setdefault('judgement_remap',{})[match[1]] = match[2]
        elif prop.lower().split('=')[0] in VISUAL_PROPERTIES:
            result.setdefault('visual_properties',[]).append(prop)
        else:
            # Unknown rendering/editor properties do not invalidate the group's
            # supported notes. The raw properties remain on Document.groups.
            result.setdefault('ignored_properties',[]).append(prop)
    return result


@dataclass
class Document:
    source: str
    header: dict
    groups: list
    events: list
    errors: list
    warnings: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    alignment: list = field(default_factory=list)

    def lossless_text(self):
        return self.source


def parse_text(source: str, identity="chart") -> Document:
    header, groups, events, errors = {}, [{"id": 0, "properties": []}], [], []
    warnings, skipped = [], []
    group, body = 0, False
    for line_no, line in enumerate(source.splitlines(), 1):
        s = line.strip().lstrip("\ufeff")
        if not s or s.startswith("//"):
            continue
        if not body:
            if s == "-":
                body = True
            elif ":" in s:
                k, v = s.split(":", 1)
                header[k] = v
            else:
                errors.append({"line": line_no, "message": "invalid header"})
            continue
        if s.startswith("timinggroup(") and s.endswith("){"):
            if group:
                errors.append({"line": line_no, "message": "nested timinggroup"})
            group = len(groups)
            props = next(csv.reader([s[len("timinggroup("):-2]]))
            # Native AFF combines flags with underscores. Named ArcCreate options
            # retain underscores in their values. Unknown tokens remain explicit.
            props = [v for p in props for v in (p.split("_") if "=" not in p else [p])]
            groups.append({"id": group, "properties": [p.strip() for p in props if p.strip()]})
            groups[-1]['property_values'] = property_values(groups[-1]['properties'])
            continue
        if s == "};":
            if not group:
                errors.append({"line": line_no, "message": "unmatched group end"})
            group = 0
            continue
        name_match = re.match(r'([A-Za-z_][\w]*)', s)
        statement = name_match[1] if name_match else 'tap' if s.startswith('(') else None
        if statement not in STATEMENTS and statement != 'timinggroup':
            skipped.append({'line': line_no, 'raw': line, 'group': group,
                            'statement': statement, 'reason': 'unsupported_statement'})
            continue
        control_match = re.match(r'^scenecontrol\s*\(\s*[^,]*,\s*([^,\s)]+)', s)
        if control_match and CONTROL_ALIASES.get(control_match[1], control_match[1]) not in SCENE_CONTROLS:
            skipped.append({'line': line_no, 'raw': line, 'group': group,
                            'statement': 'scenecontrol', 'control': control_match[1],
                            'reason': 'unsupported_scenecontrol'})
            continue
        flags = {p.lower() for p in groups[group]["properties"]}
        eid = "e-" + hashlib.sha256(f"{identity}:{line_no}:{s}".encode()).hexdigest()[:20]
        e = {"id": eid, "line": line_no, "group": group, "raw": line,
             "input_status": "noinput" if "noinput" in flags else "autoplay" if "autoplay" in flags else "input_candidate"}
        try:
            m = re.fullmatch(r"([a-z]*)\((.*?)\)(.*);", s)
            if not m:
                raise ValueError("unrecognized statement")
            typ, args, tail = m.groups()
            a = [v.strip() for v in next(csv.reader([args]))]
            typ = typ or "tap"
            e["type"] = typ
            e["raw_args"] = a.copy()
            # Check the control name before reading values: extension payloads
            # can be arbitrary strings, arrays, expressions or extra arguments.
            if typ == 'scenecontrol' and len(a) >= 2: a[1] = CONTROL_ALIASES.get(a[1], a[1])
            if typ == 'scenecontrol' and len(a) >= 2 and a[1] not in SCENE_CONTROLS:
                skipped.append({'line': line_no, 'raw': line, 'group': group,
                                'statement': typ, 'control': a[1],
                                'reason': 'unsupported_scenecontrol'})
                continue
            if typ in ("tap", "hold"):
                if tail or len(a) != (2 if typ == "tap" else 3):
                    raise ValueError("invalid ground event")
                # Some imported AFF dialects use fractional ground positions.
                # Keep the authored value; never round it to a different key.
                lane=int(a[-1]) if re.fullmatch(r'[+-]?\d+',a[-1]) else float(a[-1])
                if not math.isfinite(lane):raise ValueError('nonfinite ground position')
                e.update(t=int(a[0]), lane=lane)
                if typ == "hold":
                    e["end"] = int(a[1])
                    if e["end"] < e["t"]:
                        raise ValueError("reversed hold")
                    if e["end"] == e["t"]:
                        warnings.append({"line": line_no, "code": "zero_duration_hold", "preserved": True})
            elif typ == "arc":
                if len(a) not in (10, 11) or a[9] not in ("true", "false", "designant") or a[4] not in CURVES[1:]:
                    raise ValueError("invalid curve statement")
                # The AFF arc statement writes two different things: an arc (skyline false), a long note that is
                # held, and a trace (skyline true or designant), a line that is never played and only carries
                # arctaps. They become different event types here, so nothing after the parser can mix them up.
                if a[9] != "false": e["type"] = typ = "trace"
                e.update(t=int(a[0]), end=int(a[1]), x0=float(a[2]), x1=float(a[3]),
                         curve=a[4], y0=float(a[5]), y1=float(a[6]), color=int(a[7]),
                         sfx=a[8], arctaps=[],
                         curve_resolution=float(a[10]) if len(a) == 11 else 1.0,
                         curve_resolution_explicit=len(a) == 11)
                if typ == "trace": e["trace_kind"] = a[9]          # 'true' or 'designant'
                if not math.isfinite(e["curve_resolution"]) or e["curve_resolution"] <= 0:
                    raise ValueError("invalid curve resolution")
                if (e["end"] < e["t"] and typ == "arc") or not all(math.isfinite(e[k]) for k in ("x0", "x1", "y0", "y1")):
                    raise ValueError("invalid curve time/coordinates")
                if e["end"] < e["t"]:
                    warnings.append({"line": line_no, "code": "reversed_trace_interval", "preserved": True})
                if tail:
                    if not (tail.startswith("[") and tail.endswith("]")):
                        raise ValueError("invalid arctap list")
                    rest = re.sub(r"arctap\([^()]*\)", "", tail[1:-1]).replace(",", "").strip()
                    if rest:
                        raise ValueError("invalid arctap syntax")
                    for j, at in enumerate(re.findall(r"arctap\(([^()]*)\)", tail)):
                        parts = at.split(",")
                        if len(parts) not in (1, 2):
                            raise ValueError("invalid arctap width")
                        t = int(parts[0]); width = float(parts[1]) if len(parts) == 2 else 1.0
                        if not math.isfinite(width) or width <= 0:
                            raise ValueError("invalid arctap width")
                        if not min(e["t"],e["end"]) <= t <= max(e["t"],e["end"]):
                            warnings.append({"line": line_no, "code": "arctap_outside_carrier", "time": t, "distance_ms": min(abs(t-e["t"]),abs(t-e["end"])), "preserved": True})
                        e["arctaps"].append({"id": f"{eid}:at{j}", "t": t, "width": width,
                                             "width_explicit": len(parts) == 2})
            elif typ == "flick":
                if tail or len(a) != 5:
                    raise ValueError("invalid flick")
                e.update(t=int(a[0]), x=float(a[1]), y=float(a[2]), dx=float(a[3]), dy=float(a[4]))
                if not all(math.isfinite(e[k]) for k in ("x", "y", "dx", "dy")):
                    raise ValueError("nonfinite flick value")
            elif typ == "timing":
                if len(a) != 3 or tail:
                    raise ValueError("invalid timing")
                e.update(t=int(a[0]), bpm=float(a[1]), divisor=float(a[2]))
                if not math.isfinite(e['bpm']) or not math.isfinite(e['divisor']):
                    raise ValueError('nonfinite timing value')
            elif typ == "camera":
                if tail or len(a)!=9 or a[7] not in CAMERA_EASINGS:
                    raise ValueError('invalid camera')
                e.update(t=int(a[0]),args=a[1:],translation=[float(x) for x in a[1:4]],
                         rotation=[float(x) for x in a[4:7]],easing=a[7],duration_ms=int(a[8]))
                if not all(math.isfinite(v) for v in e['translation']+e['rotation']):
                    raise ValueError('nonfinite camera value')
                if e['duration_ms']<0:raise ValueError('negative camera duration')
            elif typ == "scenecontrol":
                if tail or len(a)<2:raise ValueError('invalid scenecontrol')
                e.update(t=int(a[0]), args=a[1:])
                name=a[1];e['control']=name
                if name in SCENE_CONTROLS:
                    if len(a)!=(2 if name in {'trackhide','trackshow'} else 4):
                        raise ValueError('invalid scenecontrol arity')
                    if len(a)==4:
                        e.update(value=float(a[2]),state=int(a[3]))
                        if not math.isfinite(e['value']):raise ValueError('nonfinite scenecontrol value')
                        if name in {'enwidenlanes','enwidencamera','trackdisplay'}:
                            e['duration_ms']=e['value']
            else:
                raise ValueError('invalid supported statement')
        except (ValueError, IndexError, csv.Error) as exc:
            e.update(type="unparsed", error=str(exc))
            errors.append({"line": line_no, "message": str(exc)})
        events.append(e)
        if e["type"] == "arc" and e["arctaps"]:            # arctaps written on an arc: the arc stays a long note and a
            carrier = {k: v for k, v in e.items() if k != "arctaps"}   # trace of the same shape carries the arctaps
            carrier.update(id=eid + ":carrier", type="trace", trace_kind="carrier", arctaps=e["arctaps"])
            events.append(carrier)
        if e["type"] == "arc":
            del e["arctaps"]
    if not body or group:
        errors.append({"message": "missing separator/closing timinggroup"})
    try:
        offset = int(header.get("AudioOffset", 0))
    except ValueError:
        errors.append({"message": "invalid AudioOffset"})
        offset = 0
    doc = Document(source, header, groups, events, errors, warnings, skipped)
    if not errors:
        from .judgment_time import normalize_judgments
        doc.alignment = normalize_judgments(doc)
    for e in events:
        if "t" in e: e["audio_t_ms"] = e["t"] + offset
        if "end" in e: e["audio_end_ms"] = e["end"] + offset
    return doc


def require_valid(doc):
    """Reject malformed supported syntax before filtering, tokenization or scoring."""
    if doc.errors:
        error = doc.errors[0]
        raise ValueError(f"AFF line {error.get('line', '?')}: {error['message']}")
    return doc


def parse_file(path):
    # newline="" preserves source line endings for a byte-level UTF-8 roundtrip.
    with Path(path).open(encoding="utf-8", newline="") as f:
        return parse_text(f.read(), str(path))

