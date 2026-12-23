"""Annotation-free evaluation from XES3G5M metadata, held-out answers, and
optionally an independently run automatic LLM judge.

These are *retrospective proxies*, NOT teacher ratings, student learning
improvements, or experimentally identified causal effects.
"""
from __future__ import annotations
from collections import defaultdict
import math
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .io_utils import read_json,read_jsonl,write_json
from .retrieval import MODES,CONTRASTS,pool_ceiling

def answer_text(answer):
    if isinstance(answer,(list,tuple)):
        return ";".join(map(str,answer))
    if answer is None:return ""
    return str(answer).strip()

def explicit_answer_disclosure(feedback,answer):
    """HIGH-PRECISION disclosure proxy: explicit 'answer is X' assertion.

    A missing flag does NOT prove no answer disclosure. Short substrings like 1
    in 1/2 must not automatically count as answer leaks.
    """
    ans=answer_text(answer)
    if not ans or len(ans)>90:return None
    escaped=re.escape(ans)
    prefix=r"(?:答案|结果|最终答案|所以答案|正确选项)\s*(?:是|为|等于|[:：])\s*"
    return int(bool(re.search(prefix+escaped+r"(?![0-9A-Za-z./])",
                              feedback,flags=re.IGNORECASE)))

def lexical_grounding_proxy(feedback,question,retrieved):
    """Token-free char 3-gram overlap, excluding ngrams already in the question.

    This is a lexical agreement proxy, not semantic fact checking.
    """
    def chars(s):
        return re.sub(r"\s+","",s)
    def grams(s):
        s=chars(s)
        return {s[i:i+3] for i in range(max(0,len(s)-2))}
    original=grams(question)
    reply=grams(feedback)-original
    corpus=grams("".join(x["text"] for x in retrieved))-original
    return float(len(reply&corpus)/len(reply)) if reply else None

def safe_auc(labels,probabilities):
    if len(labels)<2 or len(set(labels))!=2:return None
    return float(roc_auc_score(labels,probabilities))


def state_prediction(scenario_rows,labels):
    from .calibration import question_probability,probability_metrics
    return probability_metrics([labels[s["scenario_id"]]["target_response"] for s in scenario_rows],
                               [question_probability(s) for s in scenario_rows])

def matched_state_sensitivity(rows,scenarios,min_delta=.15):
    from itertools import combinations
    by_qid=defaultdict(list)
    for sc in scenarios:by_qid[sc["target_qid"]].append(sc)
    pairs=[]
    for group in by_qid.values():
        for a,b in combinations(group,2):
            if a["scenario_id"].rsplit(":",1)[0]==b["scenario_id"].rsplit(":",1)[0]:continue
            shared=set(a["target_skills"])&set(b["target_skills"])
            if shared and np.mean([abs(a["state"].get(k,.5)-b["state"].get(k,.5)) for k in shared])>=min_delta:
                pairs.append((a["scenario_id"],b["scenario_id"]))
    result={}
    for mode in MODES:
        lookup={r["scenario_id"]:[d["doc_id"] for d in r["retrieved"]] for r in rows if r["mode"]==mode}
        valid=[(a,b) for a,b in pairs if a in lookup and b in lookup]
        changes=sum(lookup[a][0]!=lookup[b][0] for a,b in valid)
        result[mode]={"n_pairs":len(valid),"top1_changes":changes,
                      "top1_change_fraction":changes/len(valid) if valid else None,
                      "top3_set_changes":sum(set(lookup[a])!=set(lookup[b]) for a,b in valid)}
    return result

def agreement(a,b):
    from sklearn.metrics import cohen_kappa_score
    from .judge import CATEGORIES
    out={}
    for metric in CATEGORIES:
        x=np.array([a[k]["scores"][metric] for k in sorted(a)])
        y=np.array([b[k]["scores"][metric] for k in sorted(a)])
        kappa=cohen_kappa_score(x,y,labels=list(range(5)),weights="quadratic") if len(set(x)|set(y))>1 else None
        out[metric]={"n":len(x),"quadratic_weighted_kappa":float(kappa) if kappa is not None and np.isfinite(kappa) else None,
                     "exact_agreement":float(np.mean(x==y)),"within_one":float(np.mean(abs(x-y)<=1)),
                     "mean_absolute_difference":float(np.mean(abs(x-y)))}
    return out

def evaluate(data_dir,scenarios_path,labels_path,run_path,output,judge_path=None,
             checkpoint=None,seed=42,judge2_path=None,relevance_path=None,draws=2000):
    from .statistics import Accumulator
    from .retrieval_eval import retrieval_scores
    from .provenance import file_hash,checked_rows
    from .judge import check_family,canonical_family,CATEGORIES
    from .relevance import pairs_from_run
    root=Path(data_dir);source=read_json(root/"manifest.json")
    cases=checked_rows(scenarios_path,lambda r:r["scenario_id"])
    labels=checked_rows(labels_path,lambda r:r["scenario_id"])
    records=checked_rows(run_path,lambda r:(r["scenario_id"],r["mode"]))
    expected={(sid,m) for sid in cases for m in MODES}
    if set(cases)!=set(labels) or set(records)!=expected:raise ValueError("Incomplete paired run or labels")
    if any(r.get("dataset")!=source["dataset"] for r in records.values()):
        raise ValueError("Dataset provenance mismatch")
    if len({r.get("run_fingerprint") for r in records.values()})!=1:
        raise ValueError("Mixed generation configurations")
    real_gen=all(r.get("is_real_llm") is True for r in records.values())
    run_hash=file_hash(run_path)
    def load_judges(path):
        if not path:return {},False,None
        graded=checked_rows(path,lambda r:(r["scenario_id"],r["mode"]))
        if set(graded)!=expected or any(r.get("run_sha256")!=run_hash for r in graded.values()):
            raise ValueError("Judge output does not match complete run")
        families={r["judge_family"] for r in graded.values()}
        models={r["judge_model"] for r in graded.values()}
        if len(families)!=1 or len(models)!=1:raise ValueError("Mixed judge identities")
        family=next(iter(families));model=next(iter(models))
        real=all(r.get("is_real_judge") is True for r in graded.values())
        if real:check_family(model,family,list(records.values()))
        for r in graded.values():
            if set(r["scores"])!=set(CATEGORIES) or any(type(v) is not int or not 0<=v<=4 for v in r["scores"].values()):
                raise ValueError("Invalid judge score")
        return graded,real,{"family":family,"model":model}
    judge,real_judge,j1=load_judges(judge_path)
    judge2,real_judge2,j2=load_judges(judge2_path)
    if judge and judge2 and canonical_family(j1["family"])==canonical_family(j2["family"]):
        raise ValueError("Two judges must be from different families")
    rel={};real_rel=False
    if relevance_path:
        rel=checked_rows(relevance_path,lambda r:(r["target_qid"],r["doc_id"]))
        if set(rel)!=set(pairs_from_run(list(records.values()))) or any(r.get("run_sha256")!=run_hash for r in rel.values()):
            raise ValueError("Incomplete or mismatched relevance scores")
        if any(type(r["relevance"]) is not int or not 0<=r["relevance"]<=4 for r in rel.values()):
            raise ValueError("Invalid relevance score")
        identities={(r["judge_model"],r["judge_family"]) for r in rel.values()}
        if len(identities)!=1:raise ValueError("Mixed relevance judge identity")
        real_rel=all(r.get("is_real_judge") is True for r in rel.values())
        if real_rel:check_family(*next(iter(identities)),list(records.values()))
    answers=read_json(root/"answer_key_EVAL_ONLY.json")
    docs={d["doc_id"]:d for d in read_jsonl(root/"corpus.jsonl")}
    acc=Accumulator();window_acc=Accumulator();component_acc=Accumulator()
    # Components of the question-window bipartite graph preserve both dependencies.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    for sid,sc in cases.items():
        union("q:"+sc["target_qid"],"w:"+sc.get("window_id",sid.rsplit(":",1)[0]))
    condition_rows=defaultdict(list);per_case={}
    for sid,sc in cases.items():
        q=sc["target_qid"];lab=labels[sid]
        window=sc.get("window_id",sid.rsplit(":",1)[0]);component=find("q:"+q)
        def add(metric,value):
            acc.add(metric,q,value);window_acc.add(metric,window,value);component_acc.add(metric,component,value)
        pool=records[(sid,"rag")]["candidate_ids"]
        if len(set(pool))!=len(pool) or (not source["is_toy_fixture"] and len(pool)!=40):
            raise ValueError("Invalid fixed pool")
        ceiling=pool_ceiling([docs[i] for i in pool],sc["target_skills"],records[(sid,"rag")]["k"])
        add("pool_ceiling/TCR@3",ceiling)
        for a,b in (("rag","kt_prompt"),("kt_retrieval","kt_retrieval_prompt"),
                    ("concept_only","concept_only_prompt")):
            if [d["doc_id"] for d in records[(sid,a)]["retrieved"]]!=[d["doc_id"] for d in records[(sid,b)]["retrieved"]]:
                raise ValueError("Prompt-only retrieval design check failed")
        for mode in MODES:
            key=(sid,mode);r=records[key];retrieved=r["retrieved"]
            if r["candidate_ids"]!=pool or not {d["doc_id"] for d in retrieved}<=set(pool):
                raise ValueError("Candidate pool differs across conditions")
            if r["target_qid"]!=q or len(retrieved)!=r["k"] or len({d["doc_id"] for d in retrieved})!=r["k"]:
                raise ValueError("Invalid run alignment or top-k")
            scores=retrieval_scores(retrieved,sc,lab)
            scores["ceiling_gap"]=ceiling-scores["TCR@3"]
            scores["explicit_answer_leak"]=explicit_answer_disclosure(r["feedback"],answers.get(q,{}).get("answer"))
            scores["lexical_grounding_proxy"]=lexical_grounding_proxy(r["feedback"],r["question"],retrieved)
            scores["length_characters"]=len(r["feedback"])
            if rel:
                values=[rel[(q,d["doc_id"])]["relevance"] for d in retrieved]
                scores["independent_relevance_mean"]=float(np.mean(values))
                scores["independent_relevance_precision"]=float(np.mean(np.array(values)>=3))
                scores["independent_relevance_top1"]=values[0]
            for prefix,grades in (("judge1_",judge),("judge2_",judge2)):
                if grades:scores.update({prefix+k:v for k,v in grades[key]["scores"].items()})
            if judge and judge2:
                for m in CATEGORIES:scores["judge_mean_"+m]=(judge[key]["scores"][m]+judge2[key]["scores"][m])/2
            per_case[key]=scores
            for metric,value in scores.items():add(mode+"/"+metric,value)
            condition_rows[mode].append(scores)
        for name,(a,b) in CONTRASTS.items():
            for metric,value in per_case[(sid,a)].items():
                other=per_case[(sid,b)].get(metric)
                if value is not None and other is not None:
                    add("contrast/"+name+"/"+metric,value-other)
    summary=acc.summary(seed,draws)
    window_summary=window_acc.summary(seed,draws)
    component_summary=component_acc.summary(seed,draws)
    for report,label in ((window_summary,"student_window"),(component_summary,"question_window_component")):
        for obj in report.values():
            obj["n_clusters"]=obj.pop("n_question_clusters")
            obj["cluster"]=label
    # Condition summaries and complete confidence intervals.
    conditions={m:{metric:summary.get(m+"/"+metric,{}).get("mean") for metric in condition_rows[m][0]} for m in MODES}
    paired={name:{metric:summary.get("contrast/"+name+"/"+metric) for metric in condition_rows[a][0]}
            for name,(a,b) in CONTRASTS.items()}
    kt_all=None
    if checkpoint:
        from .kt import load_model,evaluate_model
        model,vocab=load_model(checkpoint)
        kt_all=evaluate_model(model,list(read_jsonl(root/"test.jsonl")),vocab)
    status=("real_completed" if not source["is_toy_fixture"] and not source.get("truncated_input",False)
            and real_gen and real_judge and real_judge2 and real_rel else "synthetic_or_partial")
    result={"status":status,"dataset":source["dataset"],"n_scenarios":len(cases),
        "n_distinct_questions":len({s["target_qid"] for s in cases.values()}),
        "n_ECR":sum(bool(l["future_error_kcs"]) for l in labels.values()),
        "used_human_or_expert_labels":False,"generated_by_real_llm":real_gen,
        "judge1":j1,"judge2":j2,"independent_real_llm_judge":real_judge,
        "independent_relevance_real":real_rel,"agreement":agreement(judge,judge2) if judge and judge2 else None,
        "kt_on_selected_scenarios":state_prediction(list(cases.values()),labels),
        "kt_on_full_test_windows":kt_all,"conditions":conditions,"paired_bootstrap":paired,
        "metrics_with_ci":summary,"student_window_sensitivity_ci":window_summary,
        "question_window_component_sensitivity_ci":component_summary,"bootstrap_draws":draws,
        "agreement_by_condition":{m:agreement({k:v for k,v in judge.items() if k[1]==m},
              {k:v for k,v in judge2.items() if k[1]==m}) for m in MODES} if judge and judge2 else None,
        "exposure_distribution":{m:{str(i):sum(row.get("judge1_answer_exposure")==i for row in condition_rows[m])
              for i in range(5)} for m in MODES} if judge else None,
        "state_sensitivity":matched_state_sensitivity(list(records.values()),list(cases.values())),
        "warnings":["No human ratings or evidence of learning gains.",
                    "Judge agreement is inter-model agreement, not validation against experts.",
                    "KC-tag recall is self-referential; relevance ratings are model-based independent checks.",
                    "Exposure is ordinal severity, not a disclosure rate; report CIs and avoid claiming practical importance without a prespecified threshold.",
                    "Question-cluster intervals are not causal estimates; cross-question learner dependence may remain."]}
    write_json(output,result)
    return result
