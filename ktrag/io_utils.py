"""JSON / JSONL helpers; JSON encoding always preserves Chinese characters."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f"Invalid JSONL line {line_no} in {path}") from err

def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n

def stable_int(text, modulus=1000000):
    return int(hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:12], 16) % modulus

def token_list(value, delimiter=","):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value]
    return [part.strip() for part in str(value).split(delimiter)]

def normalize_question(text):
    import re
    import unicodedata
    text=unicodedata.normalize("NFKC",str(text)).lower()
    return re.sub(r"[\s?!。？！,，;；:：]+", "", text)

def unique(items):
    return list(dict.fromkeys(items))
