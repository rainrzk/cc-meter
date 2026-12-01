"""Cyclic whole-chart optimization using only supplied targets."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import random
import time
import numpy as np
import torch
from .model import CCMeter
from .events import tensorize, AXES
from .parser import parse_file
from .graph import aggregate, loss as graph_loss
from .cc_calibration import fit_frozen_cc, effective_l2
from .train import pack, chunks, atomic_json


def configure_stage(model, axis=None, training=True):
    model.zero_grad(set_to_none=True)
    model.requires_grad_(training and axis is None)
    model.train(training)
    if training and axis is not None:
        model.axes.encoder.eval()
        model.cc.eval()
        for i, head in enumerate(model.axes.heads):
            head.requires_grad_(i == axis)
            head.train(i == axis)


def calibrate_head(model, optimizer, predictions, labelled, charts, weights, jobs):
    penalty = effective_l2(.001, 32, jobs, sum(weights.values()))
    result = fit_frozen_cc(model, [predictions[c]['axes'] for c in labelled],
                          [charts[c]['cc'] for c in labelled],
                          sample_weight=[weights[c] for c in labelled], l2=penalty)
    for parameter in model.cc.parameters():
        optimizer.state.pop(parameter, None)
    w = model.cc.weights.detach().cpu()
    b = model.cc.bias.detach().cpu()
    adjusted = {c:dict(axes=p['axes'], cc=float((torch.tensor(p['axes'])*w).sum()+b))
                for c, p in predictions.items()}
    return result, adjusted


def train(manifest, output, initial=None, device=None, cycles=6, joint_epochs=6, axis_epochs=3):
    if min(cycles, joint_epochs, axis_epochs) < 1:
        raise ValueError('Stage lengths must be positive')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads(manifest.read_text())
    seed = 20261201
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(5)
    rng = random.Random(seed)
    device = device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    charts = {}; cache = {}; original_hashes = {}
    for row in source['charts']:
        chart = dict(row); cid = chart['id']; path = manifest.parent/chart['path']
        if cid in charts:
            raise ValueError('Chart IDs must be unique; duplicate AFFs may have different IDs')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if chart.get('sha256', digest) != digest:
            raise ValueError('Chart digest mismatch')
        if chart.get('cc') is not None and not math.isfinite(float(chart['cc'])):
            raise ValueError('CC targets must be finite')
        chart['sha256'] = digest
        charts[cid] = chart; original_hashes[path] = digest
        cache[cid] = tensorize(parse_file(path))
    relations = aggregate(source.get('graphs', []), charts)
    labelled = [cid for cid, row in charts.items() if row.get('cc') is not None]
    if not labelled and not relations:
        raise ValueError('At least one observed target is required')
    graph_ids = {r[key] for r in relations for key in ['left','right']}
    families = Counter(charts[c].get('family', c) for c in labelled)
    weights = {c:len(labelled)/len(families)/families[charts[c].get('family', c)] for c in labelled}
    jobs_count = math.ceil(len(labelled)/32) + math.ceil(len(relations)/16)
    saved = torch.load(initial, map_location='cpu', weights_only=True) if initial else None
    model = CCMeter(**saved['config'] if saved else {}).to(device)
    if saved:
        model.load_state_dict(saved['state'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.001)
    history = []; calibration_history = []
    best = float('inf'); best_step = 0; step = 0; start = time.monotonic()
    atomic_json(output/'supervision.json', dict(charts=len(charts), cc_targets=len(labelled),
                graph_terms=len(relations), graph_charts=len(graph_ids),
                no_targets=len(set(charts)-set(labelled)-graph_ids), unknown_relation_targets=0))
    atomic_json(output/'protocol.json', dict(cycles=cycles, min_cycles=min(4,cycles),
                joint_epochs=joint_epochs, axis_epochs=axis_epochs, learning_rate=1e-5,
                cycle_patience=3, lr_plateau=2, min_lr_scale=.25, weight_decay=.001,
                optimizer='persistent AdamW; reset only CC moments after the exact solve',
                data_policy='all supplied targets are training targets',
                selection='observed-target objective; no held-out generalization claim'))

    def predict():
        model.eval(); predictions = {}
        with torch.inference_mode():
            for micro in chunks(list(charts), cache):
                axes, cc = model(*pack(micro, cache, device))
                predictions.update({cid:dict(axes=axes[i].cpu().tolist(), cc=float(cc[i].cpu()))
                                    for i,cid in enumerate(micro)})
        return predictions

    def save_model(path, score, selected_step=None):
        tmp = path.with_suffix('.tmp')
        torch.save(dict(config=model.config, state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        step=step if selected_step is None else selected_step, objective=score), tmp)
        tmp.replace(path)

    def evaluate(cycle, phase, axis=None, predictions=None, record=True):
        nonlocal step, best, best_step
        predictions = predictions if predictions is not None else predict()
        cc_sum = sum(.5*weights[c]*(predictions[c]['cc']-charts[c]['cc'])**2 for c in labelled)/32
        relation_sum = sum(r['weight']*float(graph_loss(torch.tensor(predictions[r['left']]['axes'][r['a']]),
                           torch.tensor(predictions[r['right']]['axes'][r['b']]), r['kind'], r['relative']))
                           for r in relations)/16
        score = (cc_sum+.35*relation_sum)/jobs_count + float(.001*model.cc.weights.detach().square().sum().cpu())
        if not math.isfinite(score):
            raise ArithmeticError('Nonfinite training objective')
        if record:
            step += 1
        if score < best-1e-5:
            best = score; best_step = step; save_model(output/'best.pt', score)
        if record:
            row = dict(step=step, cycle=cycle, phase=phase, axis=None if axis is None else AXES[axis],
                       objective=score, best_step=best_step,
                       cc_fit_mae=sum(abs(predictions[c]['cc']-charts[c]['cc']) for c in labelled)/len(labelled) if labelled else None,
                       seconds=time.monotonic()-start)
            history.append(row); atomic_json(output/'history.json', history)
            atomic_json(output/'state.json', dict(status='running', **row))
            print(json.dumps(row), flush=True)
        return predictions, score

    def calibration(cycle, predictions):
        if not labelled:
            return evaluate(cycle, 'cc_skipped', predictions=predictions)
        result, adjusted = calibrate_head(model, optimizer, predictions, labelled, charts, weights, jobs_count)
        calibration_history.append(dict(cycle=cycle, step=step, **result))
        atomic_json(output/'calibration.json', calibration_history)
        return evaluate(cycle, 'cc_calibration', predictions=adjusted)

    initial_predictions, _ = evaluate(0, 'baseline', record=False)
    rate_scale = 1.; previous = None; stale = 0; plateau = 0
    for cycle in range(1, cycles+1):
        order = list(range(5)); offset = ((cycle-1)*2)%5
        order = order[offset:] + order[:offset]
        for axis, epochs in [(None,joint_epochs)] + [(i,axis_epochs) for i in order]:
            configure_stage(model, axis)
            for group in optimizer.param_groups:
                group['lr'] = 1e-5 * rate_scale
            active = relations if axis is None else [r for r in relations if r['a']==axis or r['b']==axis]
            frozen = {k:v.detach().cpu().clone() for k,v in model.named_parameters() if not v.requires_grad}
            for epoch in range(epochs):
                configure_stage(model, axis)
                chart_order = labelled.copy(); edge_order = active.copy()
                rng.shuffle(chart_order); rng.shuffle(edge_order)
                jobs = [('cc',chart_order[k:k+32]) for k in range(0,len(chart_order),32)]
                jobs += [('graph',edge_order[k:k+16]) for k in range(0,len(edge_order),16)]
                rng.shuffle(jobs)
                for kind, batch in jobs:
                    optimizer.zero_grad(set_to_none=True)
                    if kind=='cc':
                        for micro in chunks(batch, cache):
                            _, cc = model(*pack(micro,cache,device))
                            target=cc.new_tensor([charts[c]['cc'] for c in micro])
                            weight=cc.new_tensor([weights[c] for c in micro])
                            loss=.5*(weight*(cc-target).square()).sum()/32
                            if not torch.isfinite(loss):
                                raise ArithmeticError('Nonfinite CC loss')
                            loss.backward()
                    else:
                        ids=sorted({r[key] for r in batch for key in ['left','right']}); values={}
                        for micro in chunks(ids,cache):
                            axes,_=model(*pack(micro,cache,device))
                            values.update({cid:axes[i] for i,cid in enumerate(micro)})
                        loss=sum(r['weight']*graph_loss(values[r['left']][r['a']],values[r['right']][r['b']],
                                                       r['kind'],r['relative']) for r in batch)/16
                        if not torch.isfinite(loss):
                            raise ArithmeticError('Nonfinite graph loss')
                        (.35*loss).backward()
                    if axis is None:
                        (.001*model.cc.weights.square().sum()).backward()
                    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                    if not torch.isfinite(norm):
                        raise ArithmeticError('Nonfinite gradient')
                    optimizer.step()
                for key,value in model.named_parameters():
                    if key in frozen and not torch.equal(value.detach().cpu(),frozen[key]):
                        raise RuntimeError('A frozen parameter changed')
                predictions,_=evaluate(cycle,'joint' if axis is None else 'axis',axis)
            if axis is None:
                predictions,_=calibration(cycle,predictions)
        predictions,score=calibration(cycle,predictions)
        improving=previous is None or score < previous-1e-5
        stale=0 if improving else stale+1;plateau=0 if improving else plateau+1
        previous=score
        if plateau>=2:
            rate_scale=max(.25,rate_scale*.5);plateau=0
        torch.save(dict(config=model.config,state=model.state_dict(),optimizer=optimizer.state_dict(),
                        cycle=cycle,rate_scale=rate_scale),output/'training-state.pt')
        if cycle>=min(4,cycles) and stale>=3:
            break
    for path,digest in original_hashes.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('A source chart changed')
    saved=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    torch.save(saved,output/'joint.pt');model.load_state_dict(saved['state'],strict=True)
    predictions=predict()
    if labelled:
        result,predictions=calibrate_head(model,optimizer,predictions,labelled,charts,weights,jobs_count)
        atomic_json(output/'final-calibration.json',result)
        save_model(output/'best.pt',best,best_step)
    atomic_json(output/'predictions.json',predictions)
    atomic_json(output/'state.json',dict(status='complete',steps=step,best_step=best_step,
                                        cycles_completed=cycle,device=device,stage='frozen_cc_calibration'))
    return predictions

