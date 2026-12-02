"""python -m cc_meter chart.aff [more.aff ...]"""
import json, sys
from pathlib import Path
from . import predict

for path in sys.argv[1:]:
    result = predict(Path(path).read_text(encoding='utf-8'))
    print(json.dumps(dict(file=path, cc=round(result['cc'], 2), **{a: round(v, 2) for a, v in result['axes'].items()})))
