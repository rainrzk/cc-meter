"""Build a self-hosted browser release from the same Python model and weights."""
from pathlib import Path
import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'
RUNTIME = ROOT / 'node_modules/pyodide'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def build():
    package = json.loads((ROOT / 'package.json').read_text())
    version = package['devDependencies']['pyodide']
    assert json.loads((RUNTIME / 'package.json').read_text())['version'] == version
    lock = json.loads((RUNTIME / 'pyodide-lock.json').read_text())
    shutil.rmtree(DIST, ignore_errors=True)
    shutil.copytree(ROOT / 'web', DIST)
    target = DIST / 'runtime'
    target.mkdir()
    for name in ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm',
                 'python_stdlib.zip', 'pyodide-lock.json', 'README.md']:
        shutil.copy2(RUNTIME / name, target / name)

    needed = ['numpy']
    copied = set()
    while needed:
        name = needed.pop()
        if name in copied:
            continue
        info = lock['packages'][name]
        cached = RUNTIME / info['file_name']
        if not cached.exists() or sha256(cached.read_bytes()) != info['sha256']:
            url = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{info['file_name']}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if sha256(data) != info['sha256']:
                raise ValueError(f'Runtime package checksum mismatch: {name}')
            cached.write_bytes(data)
        shutil.copy2(cached, target / cached.name)
        copied.add(name)
        needed.extend(info['depends'])

    files = {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / 'cc_meter').iterdir()):
            if path.suffix not in ('.py', '.json'):
                continue
            name = 'cc_meter/' + path.name
            data = path.read_bytes()
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
            files[name] = sha256(data)
    payload = buffer.getvalue()
    digest = sha256(payload)
    archive_name = f'model-{digest[:16]}.zip'
    (DIST / archive_name).write_bytes(payload)
    sys.path.insert(0, str(ROOT))
    from cc_meter.model import load_weights, parameter_count
    weights = load_weights()
    manifest = dict(name=f'Whitebox Model ({parameter_count(weights)} parameters)',
                    schema=weights['schema'], parameters=parameter_count(weights),
                    archive=archive_name, sha256=digest, files=files,
                    runtime=dict(name='Pyodide', version=version))
    (DIST / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (DIST / '.nojekyll').touch()
    print(json.dumps(dict(model=manifest['name'], sha256=digest,
                          files=len(files), runtime=version,
                          bytes=sum(p.stat().st_size for p in DIST.rglob('*') if p.is_file()))))


if __name__ == '__main__':
    build()
