// The browser executes the repository's Python sources and weights unchanged.
let engine;

async function initialize() {
  const manifestResponse = await fetch(new URL('./model.json', import.meta.url), {cache: 'no-cache'});
  if (!manifestResponse.ok) throw Error('Could not load the model manifest.');
  const manifest = await manifestResponse.json();
  const runtimeURL = new URL('./runtime/', import.meta.url);
  const {loadPyodide} = await import(new URL('pyodide.mjs', runtimeURL).href);
  const python = await loadPyodide({indexURL: runtimeURL.href});
  await python.loadPackage('numpy');
  const response = await fetch(new URL(manifest.archive, import.meta.url));
  if (!response.ok) throw Error('Could not load the model.');
  const archive = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', archive));
  const actual = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
  if (actual !== manifest.sha256) throw Error('Model checksum mismatch. Refresh and try again.');
  python.unpackArchive(archive, 'zip', {extractDir: '/home/pyodide'});
  python.runPython(`
import json
from cc_meter import predict
from cc_meter.segment import AXES

def browser_predict(source):
    result = predict(source)
    return json.dumps({'axes': [result['axes'][name] for name in AXES],
                       'cc': result['cc']}, allow_nan=False)
`);
  return {predict: python.globals.get('browser_predict'), manifest};
}

function ready() {
  if (!engine) engine = initialize().catch(error => {engine = null; throw error;});
  return engine;
}

self.onmessage = async ({data}) => {
  const {id, source, filename, type} = data;
  try {
    if (type !== 'warmup') self.postMessage({id, status: 'loading'});
    const model = await ready();
    if (type === 'warmup') {
      self.postMessage({type: 'ready', model: model.manifest.name});
      return;
    }
    self.postMessage({id, status: 'predicting'});
    const started = performance.now();
    const {axes, cc} = JSON.parse(model.predict(source));
    const seconds = (performance.now() - started) / 1000;
    if (!axes.every(Number.isFinite) || !Number.isFinite(cc)) throw Error('Invalid prediction.');
    self.postMessage({id, filename, axes, cc, seconds, model_sha256: model.manifest.sha256});
  } catch (error) {
    self.postMessage(type === 'warmup'
      ? {type: 'startup-error', error: error.message}
      : {id, error: error.message || 'Prediction failed.'});
  }
};
