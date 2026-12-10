"""Parse, filter, and select support for the whitebox model."""
from pathlib import Path
from .parser import Document, parse_text, parse_file, require_valid
from .input_filter import filter_input
from .segment import AXES, windows, select


def tokenize(source):
    if isinstance(source,Document):document=source
    elif isinstance(source,Path):document=parse_file(source)
    else:document=parse_text(source)
    document=filter_input(require_valid(document))
    rows=windows(document);picks=select(rows) if rows else {a:[] for a in AXES}
    starts={a:[rows[i]['start'] for i in picks[a]] for a in AXES}
    return dict(document=document,starts=starts,union=sorted({s for values in starts.values() for s in values}))


def tokenize_file(path):
    return tokenize(Path(path))
