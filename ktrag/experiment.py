"""Paired generation with shared pool and resume fingerprints."""
from __future__ import annotations
import json,random,time,os
from dataclasses import asdict
from pathlib import Path
from .io_utils import read_json,read_jsonl,write_json
from .generation import build_prompt,generate
from .retrieval import MODES,PROMPT_MODES,RankingConfig
from .retrieval_eval import make_ranker
from .provenance import file_hash,digest,checked_rows,versions

def run(data_dir,scenarios,output,backend="template",model="",base_url="",
        k=3,pool=40,max_scenarios=0,seed=42,resume=False,model_family="",
        temperature=0.,max_tokens=1024,dense_model="",dense_revision="",dense_device="cpu"):
    root=Path(data_dir);source=read_json(root/"manifest.json")
    cases=list(read_jsonl(scenarios))
    if max_scenarios:cases=cases[:max_scenarios]
    if not cases or len({s["scenario_id"] for s in cases})!=len(cases):
        raise ValueError("No scenarios or duplicate scenario IDs")
    if any("target_response" in s or "future_error_kcs" in s for s in cases):
        raise ValueError("Evaluation-only fields in generator input")
    if backend=="template" and not source["is_toy_fixture"]:
        raise ValueError("Template backend restricted to synthetic fixture")
    if backend=="openai_compatible" and source["is_toy_fixture"]:
        raise ValueError("Do not send synthetic fixture to a paid generator")
    model_used=(model or os.environ.get("GEN_MODEL") or os.environ.get("LLM_MODEL","")
                if backend=="openai_compatible" else "SMOKE_TEST_NON_LLM")
    family=(model_family or os.environ.get("GEN_FAMILY","")).strip().lower()
    if backend=="openai_compatible":
        from .judge import canonical_family,known_family
        family=canonical_family(family)
        if not family or not model_used:raise ValueError("Declare exact generator model and model family")
        known=known_family(model_used)
        if known and known!=family:raise ValueError("Declared generator family conflicts with model name")
    if not source["is_toy_fixture"] and (k,pool)!=(3,40):
        raise ValueError("Real study requires top-3 and pool=40")
    ranker=make_ranker(data_dir,dense_model,dense_revision,dense_device)
    if ranker.encoder is None and not ranker.toy_dense:raise ValueError("Pinned dense model required")
    settings={"model_used":model_used,"model_family":family or "synthetic",
              "backend":backend,"k":k,"pool":pool,"dataset":source["dataset"],
              "seed":seed,"temperature":temperature,"max_tokens":max_tokens,
              "dense":ranker.dense_info,"ranking":asdict(RankingConfig()),
              "base_url":base_url or os.environ.get("GEN_BASE_URL") or os.environ.get("OPENAI_BASE_URL",""),
              "scenario_sha256":file_hash(scenarios),"corpus_sha256":file_hash(root/"corpus.jsonl"),
              "prompt_code_sha256":file_hash(Path(__file__).with_name("generation.py")),
              "retrieval_code_sha256":file_hash(Path(__file__).with_name("retrieval.py")),
              "n_scenarios":len(cases)}
    fingerprint=digest(settings)
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    existing=checked_rows(path,lambda r:(r["scenario_id"],r["mode"])) if resume else {}
    expected={(s["scenario_id"],m) for s in cases for m in MODES}
    if not set(existing)<=expected or any(r.get("run_fingerprint")!=fingerprint for r in existing.values()):
        raise ValueError("Saved results conflict with resume configuration")
    rng=random.Random(seed);completed=0
    with path.open("a" if resume else "w",encoding="utf-8") as writer:
        for sc in cases:
            ranks,candidates=ranker.rank_all(sc,k,pool,strict=not source["is_toy_fixture"])
            order=list(MODES);rng.shuffle(order)
            for mode in order:
                if (sc["scenario_id"],mode) in existing:continue
                started=time.perf_counter()
                docs=ranks[mode]
                prompts=build_prompt(sc,docs,mode in PROMPT_MODES)
                text,metadata=generate(prompts,backend,model_used,base_url,temperature,max_tokens)
                record={"scenario_id":sc["scenario_id"],"target_qid":sc["target_qid"],
                    "question":sc["question"],"target_skills":sc["target_skills"],
                    "history_length":sc["history_length"],"target_routes":sc.get("target_routes",[]),
                    "target_state":{kc:sc["state"].get(kc,.5) for kc in sc["target_skills"]},
                    "mode":mode,"retrieved":docs,"candidate_ids":[d["doc_id"] for d in candidates],
                    "feedback":text,"prompt_sha256":digest(prompts),"messages":prompts,
                    "duration_s":time.perf_counter()-started,"model_used":model_used,
                    "model_family":family or "synthetic","dataset":source["dataset"],
                    "k":k,"pool":pool,"run_fingerprint":fingerprint,**metadata}
                writer.write(json.dumps(record,ensure_ascii=False)+"\n");writer.flush()
                completed+=1
    actual=checked_rows(path,lambda r:(r["scenario_id"],r["mode"]))
    if set(actual)!=expected:raise ValueError("Incomplete experiment")
    write_json(path.with_suffix(".manifest.json"),{**settings,"run_fingerprint":fingerprint,
        "n_outputs":len(actual),"n_new_outputs":completed,"versions":versions(),
        "is_toy_fixture":source["is_toy_fixture"],"human_ratings_used":False})
    return {"n_scenarios":len(cases),"n_outputs":len(actual),"new_outputs":completed,"backend":backend}
