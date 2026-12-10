"""Tokenizer filtering: judgment eligibility and duplicate Arc removal.

The parsed Document stays unchanged. Trace geometry only carries discrete
ArcTap positions; it never enters sustained-contact or Arc-link processing.
"""
from bisect import bisect_right
from collections import defaultdict
from copy import copy
from .judgment_time import MIN_HELD_MS

NOTES = {'tap', 'hold', 'arc', 'trace', 'flick'}


def too_short(event):
    return event['type'] in ('hold', 'arc') and event['end']-event['t'] < MIN_HELD_MS


def white_tap(event):
    """An authored zero-duration white Arc is a size key, with no tolerance."""
    return (event['type'] == 'arc' and event['color'] == 3 and
            event.get('authored_t',event['t']) == event.get('authored_end',event['end']))


def filter_input(document, ignored=None):
    """Remove non-actions before support selection, retaining source provenance."""
    if ignored is None:
        ignored = []
    timings=defaultdict(list)
    for event in document.events:
        if event['type']=='timing':timings[event['group']].append((event['t'],event['bpm']))
    for rows in timings.values():rows.sort()
    def bpm(event):
        rows=timings.get(event['group'],timings.get(0,[(0,120.)]))
        return rows[max(0,bisect_right(rows,(event['t'],float('inf')))-1)][1]
    kept = []
    groups = {0}
    unique_arcs = {}
    for event in document.events:
        kind = event['type']
        reason = None
        if kind in NOTES:
            props = document.groups[event['group']].get('property_values',{})
            if props.get('noinput') or not props.get('judgement_remap',{}).get('miss','miss').startswith('miss'):
                reason = 'no_manual_judgment'
            elif kind == 'trace':
                if not event['arctaps']:
                    reason = 'trace_without_arctaps'
            elif too_short(event) and not white_tap(event):
                reason = 'minimum_ln_duration'
            elif kind == 'arc' and not white_tap(event):
                if bpm(event)==0:
                    reason='zero_bpm_arc'
                else:
                    geometry_props=tuple(sorted((k,str(v)) for k,v in props.items() if k.startswith(('judge','angle'))))
                    key=(geometry_props,)+tuple(event[k] for k in ('t','end','x0','x1','y0','y1','curve'))
                    original=unique_arcs.get(key)
                    if original is not None:
                        original['source_ids']+=event.get('source_ids',(event['id'],))
                        original['source_bindings']=tuple(sorted(set(original['source_bindings'])|set(event.get('source_bindings',((event['group'],event['color']),)))))
                        original['source_colors']=tuple(sorted(set(original['source_colors'])|set(event.get('source_colors',(event['color'],)))))
                        reason='duplicate_arc:'+original['id']
                    else:
                        event=dict(event,source_ids=event.get('source_ids',(event['id'],)),
                                   source_colors=event.get('source_colors',(event['color'],)),
                                   source_bindings=event.get('source_bindings',((event['group'],event['color']),)))
                        unique_arcs[key]=event
            if reason is None:
                groups.add(event['group'])
        if reason is None:
            kept.append(event)
        else:
            ignored.append((event['id'],reason))
    result = copy(document)
    result.events = [event for event in kept if event['type'] != 'timing' or event['group'] in groups]
    return result
