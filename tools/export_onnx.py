"""Export a weights-only browser model without private training metadata."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import onnx
import onnxruntime as ort
import torch
from cc_meter.model import CCMeter


def export(checkpoint, output):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = CCMeter(**saved['config']).eval()
    model.load_state_dict(saved['state'], strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = (torch.zeros(1, 17, 90), torch.zeros(1, 17, 4, dtype=torch.int64),
              torch.zeros(1, 17, 3), torch.ones(1, 17, dtype=torch.bool))
    names = ['numbers', 'categories', 'positions', 'mask']
    with torch.inference_mode():
        torch.onnx.export(model, inputs, str(output), input_names=names,
                          output_names=['axes', 'cc'], opset_version=17,
                          dynamo=False, external_data=False,
                          dynamic_axes={name: {1: 'events'} for name in names})
    graph = onnx.load(output)
    graph.graph.name = 'cc_meter'
    graph.doc_string = graph.graph.doc_string = ''
    graph.ClearField('metadata_props')
    for node in graph.graph.node:
        node.doc_string = ''
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    maximum_error = 0.
    for length in (2, 31, 257, 1025):
        generator = torch.Generator().manual_seed(length)
        args = (torch.randn(1, length, 90, generator=generator),
                torch.zeros(1, length, 4, dtype=torch.int64),
                torch.randn(1, length, 3, generator=generator),
                torch.ones(1, length, dtype=torch.bool))
        with torch.inference_mode():
            expected = [x.numpy() for x in model(*args)]
        actual = session.run(None, {key: value.numpy() for key, value in zip(names, args)})
        for left, right in zip(expected, actual):
            np.testing.assert_allclose(left, right, atol=3e-4, rtol=3e-5)
            maximum_error = max(maximum_error, float(np.max(np.abs(left-right))))
    manifest = dict(format_version=1, model='cc-meter.onnx',
                    sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    axes=['Execution', 'Positioning', 'Coordination', 'Reading', 'Rhythm'],
                    weights=model.cc.weights.detach().tolist(), bias=float(model.cc.bias.detach()),
                    input_version='aff-events-v1', precision='float32',
                    parameters=sum(p.numel() for p in model.parameters()))
    (output.parent/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(bytes=output.stat().st_size, parameters=manifest['parameters'],
                          maximum_export_error=maximum_error)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
