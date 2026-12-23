import hashlib,json,platform,sys
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(",",":")).encode()).hexdigest()
def versions():
    out={"python":sys.version,"platform":platform.platform()}
    for name in ("numpy","scikit-learn","torch","sentence-transformers"):
        try:out[name]=version(name)
        except PackageNotFoundError:out[name]=None
    return out
def checked_rows(path,key):
    from .io_utils import read_jsonl
    out={}
    if Path(path).exists():
        for row in read_jsonl(path):
            k=key(row)
            if k in out:raise ValueError(f"Duplicate row {k} in {path}")
            out[k]=row
    return out
