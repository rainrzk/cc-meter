"""Check the source-only release boundary before publication."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'.git', 'node_modules', 'dist', '__pycache__'}
ALLOWED_ROOTS = {'cc_meter', 'web', 'assets', 'tests', 'tools', '.github'}
ALLOWED_FILES = {'README.md', 'package.json', 'package-lock.json', 'pyproject.toml', '.gitignore'}
README = '''![CC meter architecture](assets/architecture.svg)

## Datasets

- https://github.com/HarumiEna/Arcaea-AFF
- https://github.com/TechnicalVessel/Arcaea-Chart-List
- https://rainrzk.com/art/arccreate/
'''
FORBIDDEN_EXTENSIONS = {'.aff', '.arcpkg', '.npz', '.pt', '.sqlite', '.db', '.log'}


def check():
    checked = 0
    for path in ROOT.rglob('*'):
        rel = path.relative_to(ROOT)
        if not path.is_file() or any(part in EXCLUDED for part in rel.parts):
            continue
        assert rel.parts[0] in ALLOWED_ROOTS or str(rel) in ALLOWED_FILES, f'Unexpected release path: {rel}'
        assert path.suffix not in FORBIDDEN_EXTENSIONS, f'Private artifact type: {rel}'
        assert path.suffix != '.onnx' or rel == Path('web/models/cc-meter.onnx'), 'Unexpected model file'
        if path.suffix != '.onnx':
            text = path.read_text()
            assert not re.search(r'/(?:Users)/[a-zA-Z0-9._-]+/', text), f'Local user path: {rel}'
            assert not re.search(r'[\u4e00-\u9fff]', text), f'Non-English source: {rel}'
            assert not re.search(r'gh[pousr]_[A-Za-z0-9]{20,}', text), f'Credential-like value: {rel}'
        checked += 1
    assert (ROOT/'README.md').read_text() == README, 'README must match the approved text exactly'
    print(f'Release boundary checked: {checked} files')


if __name__ == '__main__':
    check()
