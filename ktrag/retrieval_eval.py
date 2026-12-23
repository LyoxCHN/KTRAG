"""LLM-free full-window retrieval evaluation and validation-only sensitivity."""
from dataclasses import asdict,replace
from collections import defaultdict,Counter
from pathlib import Path
import csv
from .io_utils import read_json,read_jsonl,write_json
from .kt import load_model
from .scenarios import eligible_refs,iter_cases,select_pairs,window_probabilities
from .retrieval import Retriever,RankingConfig,MODES,CONTRASTS,pool_ceiling
from .statistics import Accumulator
from .provenance import file_hash
from .calibration import question_probability,probability_metrics

def retrieval_scores(items,sc,lab):
    target=set(sc["target_skills"]);errors=set(lab["future_error_kcs"])
    union={s for d in items for s in d["skills"]}
    return {"TCR@3":len(union&target)/len(target) if target else None,
            "Top1":int(bool(set(items[0]["skills"])&target)),
            "ECR@3":len(union&errors)/len(errors) if errors else None}

def make_ranker(data,dense_model="",dense_revision="",dense_device="cpu",config=None):
    source=read_json(Path(data)/"manifest.json")
    return Retriever(list(read_jsonl(Path(data)/"corpus.jsonl")),config,dense_model,
                     dense_revision,dense_device,toy_dense=source["is_toy_fixture"] and not dense_model)

def evaluate_retrieval(data,checkpoint,output,split="test",min_history=3,horizon=3,
                       pool=40,k=3,seed=42,draws=2000,device="cpu",dense_model="",
                       dense_revision="",dense_device="cpu",config=None,sample_n=0,
                       sensitivity=False):
    if split not in ("val","test") or k!=3 or min_history<1 or horizon<0:
        raise ValueError("Require val/test, k=3 and valid history/horizon")
    if sensitivity and split!="val":raise ValueError("Sensitivity grid is validation-only")
    if sensitivity and not sample_n:raise ValueError("Set a predeclared validation sample size")
    cfg=config or RankingConfig()
    source=read_json(Path(data)/"manifest.json")
    if not source["is_toy_fixture"] and pool!=40:raise ValueError("Real study requires pool=40")
    ranker=make_ranker(data,"" if sensitivity else dense_model,
                       "" if sensitivity else dense_revision,dense_device,cfg)
    if not sensitivity and ranker.encoder is None and not ranker.toy_dense:
        raise ValueError("Full study requires a pinned dense baseline")
    allowed={d["doc_id"]:d for d in ranker.documents}
    windows=list(read_jsonl(Path(data)/f"{split}.jsonl"))
    model,vocab=load_model(checkpoint,device)
    eligible=eligible_refs(windows,allowed,min_history)
    refs=select_pairs(windows,eligible,sample_n,seed,4) if sample_n else [
        r for group in eligible.values() for r in group]
    if not refs:raise ValueError("No eligible target contexts")
    acc=Accumulator();ceil_cache={};n=0;error_n=0;seen_windows=set()
    pred_y=[];pred_p=[];single_y=[];single_p=[];multi_y=[];multi_p=[]
    grid=[("default",cfg)]
    if sensitivity:
        grid += [(f"discount={x}",replace(cfg,discount=x)) for x in (0.,.15,.5,.75)]
        grid += [(f"near_dup={x}",replace(cfg,near_dup=x)) for x in (.90,.95,.99)]
        grid += [(f"wM={x}",replace(cfg,w_m=x,w_r=1-x-cfg.w_g)) for x in (.10,.15,.35,.45)]
        grid += [(f"wG={x}",replace(cfg,w_g=x,w_r=1-cfg.w_m-x)) for x in (0.,.05,.20)]
        grid += [(f"constant={x}",replace(cfg,constant=x)) for x in (.25,.75)]
    modes=("rag","kt_retrieval","concept_only","full","full_fixed_r","full_concept_only","kc_boost") if sensitivity else MODES
    for sc,lab in iter_cases(windows,allowed,model,vocab,refs,device,horizon):
        q=sc["target_qid"];n+=1;seen_windows.add(sc["window_id"])
        error_n+=bool(lab["future_error_kcs"])
        y=lab["target_response"];pred_y.append(y);pred_p.append(question_probability(sc))
        for s in sc["target_skills"]:
            if len(sc["target_skills"])==1:
                single_y.append(y);single_p.append(sc["state"].get(s,.5))
            else:
                multi_y.append(y);multi_p.append(sc["state"].get(s,.5))
        for label,setting in grid:
            ranks,candidates=ranker.rank_all(sc,k,pool,modes,strict=not source["is_toy_fixture"],
                                             config=setting,compact=True)
            ck=(q,tuple(sorted(sc["target_skills"])),setting.near_dup)
            if ck not in ceil_cache:ceil_cache[ck]=pool_ceiling(candidates,sc["target_skills"],k)
            ceiling=ceil_cache[ck]
            scores={m:retrieval_scores(items,sc,lab) for m,items in ranks.items()}
            if not sensitivity:
                for a,b in (("rag","kt_prompt"),("kt_retrieval","kt_retrieval_prompt"),
                            ("concept_only","concept_only_prompt")):
                    if ranks[a]!=ranks[b]:raise AssertionError("Prompt-only ranking changed")
            prefix=label+"/"
            if not sensitivity and ranker.encoder is not None:
                global_items=ranker.dense_global(sc,k)
                for metric,v in retrieval_scores(global_items,sc,lab).items():
                    acc.add(prefix+"dense_global/"+metric,q,v)
                    base=scores["rag"][metric]
                    if v is not None and base is not None:
                        acc.add(prefix+"contrast/dense_global_vs_rag/"+metric,q,v-base)
            acc.add(prefix+"pool_ceiling/TCR@3",q,ceiling)
            for mode,vals in scores.items():
                for metric,v in vals.items():acc.add(prefix+mode+"/"+metric,q,v)
                acc.add(prefix+mode+"/ceiling_gap",q,ceiling-vals["TCR@3"])
            for name,(a,b) in CONTRASTS.items():
                if a not in scores or b not in scores:continue
                for metric,v in scores[a].items():
                    other=scores[b][metric]
                    if v is not None and other is not None:
                        acc.add(prefix+"contrast/"+name+"/"+metric,q,v-other)
    excluded=Counter()
    for w in windows:
        for t,ev in enumerate(w["events"]):
            if not ev.get("selected",True):excluded["not_selected"]+=1
            elif t<min_history:excluded["insufficient_history"]+=1
            elif ev["qid"] not in allowed:excluded["not_in_text_corpus"]+=1
            else:excluded["eligible"]+=1
    result={"eligibility_counts":dict(excluded),"status":"synthetic_smoke" if source["is_toy_fixture"] else
            ("partial_retrieval" if source.get("truncated_input") else "retrieval_only"),
            "dataset":source["dataset"],"split":split,"all_eligible_contexts":not sample_n,
            "source_windows":len(windows),"eligible_windows":len({wi for group in eligible.values() for wi,t in group}),
            "evaluated_windows":len(seen_windows),"eligible_contexts":sum(map(len,eligible.values())),
            "n_contexts":n,"n_ECR":error_n,"n_questions":len({windows[wi]["events"][t]["qid"] for wi,t in refs}),
            "min_history":min_history,"future_horizon":horizon,"pool":pool,"k":k,
            "configurations":{label:asdict(c) for label,c in grid},"dense":ranker.dense_info,
            "checkpoint_sha256":file_hash(checkpoint),"bootstrap_draws":draws,
            "metrics":acc.summary(seed,draws),
            "eligible_question_calibration":probability_metrics(pred_y,pred_p),
            "single_KC_calibration":probability_metrics(single_y,single_p),
            "multi_KC_repeated_question_label_proxy":probability_metrics(multi_y,multi_p),
            "warnings":["KC tag metrics are circular; independent relevance judge is separate.",
                        "Single-KC response calibration is not mastery calibration.",
                        "Multi-KC labels repeat question outcomes and are not independent KC truth.",
                        "Dense is reranking within shared lexical pool; dense_global is a separate end-to-end retrieval-only baseline.",
                        "Validation sensitivity is descriptive; defaults are frozen, not selected on test."]}
    write_json(output,result)
    # Sufficient statistics for independent reproduction of the full question bootstrap.
    write_json(Path(output).with_suffix(".question_clusters.json"),
               {metric:dict(groups) for metric,groups in acc.data.items()})
    return {k:v for k,v in result.items() if k not in ("metrics","eligible_question_calibration",
             "single_KC_calibration","multi_KC_repeated_question_label_proxy")}
