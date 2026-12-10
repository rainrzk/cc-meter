"""Content identity for the active arithmetic pipeline."""
import hashlib
from pathlib import Path

INPUT_VERSION='whitebox-typed-input-v1'
MODULES=('parser.py','judgment_time.py','input_filter.py','geometry.py','segment.py','tokenizer.py','model.py','input_contract.py')


def fingerprint():
    root=Path(__file__).resolve().parent;digest=hashlib.sha256(INPUT_VERSION.encode())
    for name in MODULES:
        digest.update(name.encode());digest.update((root/name).read_bytes())
    return digest.hexdigest()
