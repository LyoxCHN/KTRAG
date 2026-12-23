"""Official XES3G5M question-level preprocessing with explicit split/provenance audit.

No training answers from the held-out test are used in the retrieval corpus.
Question text, metadata KCs and worked examples ARE dataset-public resources.
Processed student windows are NOT claimed to be full raw learner timelines.
"""
from __future__ import annotations
import csv
import re
from pathlib import Path
from collections import defaultdict

from .io_utils import read_json, write_json, write_jsonl, token_list, unique, stable_int

TRAIN_FILE = "question_level/train_valid_sequences_quelevel.csv"
TEST_FILE = "question_level/test_quelevel.csv"
META_FILE = "metadata/questions.json"
IMAGE_TAG = re.compile(r"(?:question|analysis)_[^\s\"<>]+-\d+|<img|\[image",
                       flags=re.IGNORECASE)

def concepts_from_cell(raw):
    return unique([k.strip() for k in str(raw).replace("|", "_").split("_")
                   if k.strip() and k.strip() not in ("-1", "nan", "None")])

def route_paths(raw):
    """Return distinct paths; do not merge sibling branches or assert prerequisites."""
    leaves = []
    def walk(obj):
        if isinstance(obj, dict):
            for value in obj.values(): walk(value)
        elif isinstance(obj, (list, tuple)):
            # A flat list of atom strings can represent a single path.
            if obj and all(isinstance(z, (int,float,str)) for z in obj) and all(
                not re.search(r"(?:->|[/>|→])",str(z)) for z in obj
            ):
                leaves.append([str(z).strip() for z in obj if str(z).strip()])
            else:
                for value in obj: walk(value)
        elif obj is not None:
            s=str(obj).strip()
            if not s or s.lower() in ("nan","-1","none"): return
            if s.startswith("[") and s.endswith("]"):
                import ast
                try:
                    walk(ast.literal_eval(s))
                    return
                except (ValueError,SyntaxError,TypeError):
                    pass
            # Metadata typically names hierarchical routes with separators.
            tokens=re.split(r"\s*(?:-+>|→|>|/|\||\\)\s*",s)
            leaves.append([part.strip() for part in tokens if part.strip()])
    walk(raw)
    out=[]
    seen=set()
    for path in leaves:
        seq=tuple(path)
        if seq and seq not in seen:
            seen.add(seq)
            out.append(list(seq))
    return out

def parse_sequence_row(row, window_id, max_events=200):
    qs=token_list(row.get("questions"))
    ks=token_list(row.get("concepts"))
    rs=token_list(row.get("responses"))
    ts=token_list(row.get("timestamps"))
    select_masks=token_list(row.get("selectmasks"))
    if len(qs)!=len(ks) or len(qs)!=len(rs):
        raise ValueError(f"{window_id}: inconsistent sequence lengths")
    events=[]
    for i,(qid,kc,response) in enumerate(zip(qs,ks,rs)):
        if not qid or qid=="-1" or response not in ("0","1"):
            continue
        concepts=concepts_from_cell(kc)
        if not concepts: continue
        selected=(select_masks[i]=="1") if i<len(select_masks) else True
        events.append({"qid":str(qid),"skills":concepts,
                       "response":int(response),"selected":selected,
                       "timestamp":ts[i] if i<len(ts) else ""})
        if max_events and len(events)>=max_events: break
    return {"window_id":window_id,"uid":str(row.get("uid") or window_id),
            "events":events}

def iter_sequences_csv(path,max_rows=0,max_events=200):
    with open(path,newline="",encoding="utf-8-sig") as fh:
        for row_index,row in enumerate(csv.DictReader(fh)):
            if max_rows and row_index>=max_rows: break
            data=parse_sequence_row(row,f"{Path(path).stem}:{row_index}",max_events)
            if len(data["events"])>=2:
                yield data

def prepare(dataset_root,output,max_rows=0,max_events=200,val_fraction=.2):
    root,out=Path(dataset_root),Path(output)
    if not (0<val_fraction<.5): raise ValueError("val_fraction outside (0,0.5)")
    for path in (root/TRAIN_FILE,root/TEST_FILE,root/META_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required official XES3G5M file not found: {path}")
    raw_train=list(iter_sequences_csv(root/TRAIN_FILE,max_rows,max_events))
    raw_test=list(iter_sequences_csv(root/TEST_FILE,max_rows,max_events))
    if not raw_train or not raw_test:
        raise ValueError("No nonempty question-level windows")
    threshold=int(val_fraction*1_000_000)
    train,val=[],[]
    for row in raw_train:
        target=val if stable_int("validation|"+row["uid"])<threshold else train
        target.append(row)
    test=raw_test
    if not train or not val:
        raise ValueError("No train or validation windows; increase input size.")
    sets={s:{item["uid"] for item in rows}
          for s,rows in (("train",train),("val",val),("test",test))}
    overlap={f"{a}_vs_{b}":len(sets[a]&sets[b])
             for a,b in (("train","val"),("train","test"),("val","test"))}
    if any(overlap.values()):
        raise ValueError(f"Dataset split UID overlap; investigate before reporting: {overlap}")
    meta=read_json(root/META_FILE)
    if not isinstance(meta,dict): raise ValueError("questions.json must be mapping")

    qid2skills=defaultdict(list)
    for rows in (train,val,test):
        for row in rows:
            for ev in row["events"]:
                qid2skills[ev["qid"]].extend(ev["skills"])
    matched=set(qid2skills)&set(map(str,meta.keys()))
    coverage=len(matched)/max(1,len(qid2skills))
    if coverage<.5:
        raise ValueError(f"Metadata question ID alignment={coverage:.1%}; check ID format.")
    skills={c for seq in qid2skills.values() for c in seq}
    vocabulary={"<PAD>":0,**{s:i+1 for i,s in enumerate(sorted(skills))}}
    corpus,answer_key=[],{}
    skipped_images=skipped_missing=0
    for qid,record in meta.items():
        if not isinstance(record,dict) or str(qid) not in qid2skills:continue
        qid=str(qid)
        content=str(record.get("content") or "").strip()
        analysis=str(record.get("analysis") or "").strip()
        if not content or not analysis:
            skipped_missing+=1;continue
        if IMAGE_TAG.search(content+" "+analysis):
            skipped_images+=1;continue
        corpus.append({
            "doc_id":qid,"question_text":content,
            "analysis":analysis,"text":f"题目：{content}\n讲解：{analysis}",
            "skills":unique(qid2skills[qid]),
            "routes":route_paths(record.get("kc_routes")),
        })
        answer_key[qid]={"answer":record.get("answer"),
                         "question_type":record.get("type")}
    if len(corpus)<4:
        raise ValueError("Insufficient text-only metadata entries after filtering.")
    for name,rows in (("train",train),("val",val),("test",test)):
        write_jsonl(out/f"{name}.jsonl",rows)
    write_jsonl(out/"corpus.jsonl",corpus)
    write_json(out/"vocab.json",vocabulary)
    write_json(out/"answer_key_EVAL_ONLY.json",answer_key)
    from .provenance import file_hash,versions
    is_toy=(root/".toy_fixture").exists()
    manifest={
        "dataset":"SYNTHETIC_SMOKE_FIXTURE" if is_toy else "XES3G5M",
        "is_toy_fixture":is_toy,
        "source_root":str(root.resolve()),
        "source_sha256":{f:file_hash(root/f) for f in (TRAIN_FILE,TEST_FILE,META_FILE)},
        "versions":versions(),"max_events":max_events,"validation_fraction":val_fraction,
        "public_kc_mapping_scope":"all released splits; no response values used for corpus tags",
        "truncated_input":bool(max_rows or max_events<200 and max_events!=0),
        "max_rows_per_source_file":max_rows,
        "counts":{"train_windows":len(train),"val_windows":len(val),
                  "test_windows":len(test),"corpus_documents":len(corpus),
                  "known_kcs":len(vocabulary)-1,
                  "excluded_image_docs":skipped_images,
                  "excluded_incomplete_docs":skipped_missing},
        "metadata_alignment":coverage,"student_uid_overlap":overlap,
        "cautions":[
            "Published processed windows do not uniquely reconstruct raw timelines.",
            "KC routes are taxonomic associations, not validated prerequisites.",
            "All interaction correctness for future responses is held exclusively in the eval split.",
            "Exact/near-duplicate worked solutions require contamination auditing."
        ],
    }
    write_json(out/"manifest.json",manifest)
    return manifest
