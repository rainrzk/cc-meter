"""Check the source-only release boundary before publication."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'.git', 'node_modules', 'dist', '__pycache__', 'build', 'cc_meter.egg-info'}
ALLOWED_ROOTS = {'cc_meter', 'assets', 'tests', 'tools', 'data', 'web', '.github'}
ALLOWED_FILES = {'README.md', 'pyproject.toml', 'setup.py', '.gitignore', 'package.json', 'package-lock.json'}
FORBIDDEN_EXTENSIONS = {'.aff', '.arcpkg', '.npz', '.pt', '.sqlite', '.db', '.log'}


def check():
    checked = 0
    for path in ROOT.rglob('*'):
        rel = path.relative_to(ROOT)
        if not path.is_file() or any(part in EXCLUDED for part in rel.parts):
            continue
        assert rel.parts[0] in ALLOWED_ROOTS or str(rel) in ALLOWED_FILES, f'Unexpected release path: {rel}'
        assert path.suffix not in FORBIDDEN_EXTENSIONS, f'Disallowed artifact type: {rel}'
        assert path.suffix != '.onnx', 'Unexpected model file'
        if True:
            text = path.read_text()
            assert not re.search(r'/(?:Users)/[a-zA-Z0-9._-]+/', text), f'Local user path: {rel}'
            assert not re.search(r'[\u4e00-\u9fff]', text), f'Non-English source: {rel}'
            assert not re.search(r'gh[pousr]_[A-Za-z0-9]{20,}', text), f'Credential-like value: {rel}'
        checked += 1
    for document in ROOT.rglob('*.md'):
        if any(part in EXCLUDED for part in document.relative_to(ROOT).parts): continue
        for target in re.findall(r'\]\(([^)]+)\)', document.read_text()):
            if '://' in target or target.startswith('#'): continue
            assert (document.parent / target.split('#')[0]).exists(), f'Broken documentation link: {target}'
    print(f'Release boundary checked: {checked} files')


if __name__ == '__main__':
    check()
