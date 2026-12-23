"""Select paired contexts without outcome inspection; stream all eligible contexts."""
from __future__ import annotations
import random
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch
from .io_utils import read_jsonl,write_jsonl,write_json
from .kt import load_model
from .provenance import file_hash

def eligible_refs(windows,allowed,min_history):
    by_qid=defaultdict(list)
    for wi,w in enumerate(windows):
        for t in range(min_history,len(w["events"])):
            ev=w["events"][t]
            if ev.get("selected",True) and ev["qid"] in allowed:
                by_qid[ev["qid"]].append((wi,t))
    return by_qid

def select_pairs(windows,by_qid,n,seed,max_per_window):
    if n<2 or n%2: raise ValueError("n must be positive and even for paired design")
    rng=random.Random(seed)
    counts=Counter()
    chosen=[]
    # Frequency-priority selection; no correctness or model scores.
    for q in sorted(by_qid,key=lambda q:(-len(by_qid[q]),q)):
        refs=list(by_qid[q]);rng.shuffle(refs)
        pair=[]
        for wi,t in refs:
            if counts[wi]>=max_per_window:continue
            if pair and windows[wi]["uid"]==windows[pair[0][0]]["uid"]:continue
            pair.append((wi,t))
            if len(pair)==2:break
        if len(pair)!=2:continue
        for wi,t in pair:counts[wi]+=1
        chosen.extend(pair)
        if len(chosen)==n:break
    if len(chosen)!=n:
        raise ValueError(f"Only {len(chosen)} paired contexts; reduce n or raise max-per-window")
    return chosen

@torch.no_grad()
def window_probabilities(model,vocab,events,device):
    """Row t-1 is the prediction for target position t. One forward per window."""
    k=max(len(e["skills"]) for e in events)
    x=torch.zeros((1,len(events)-1,k),dtype=torch.long,device=device)
    y=torch.tensor([[e["response"] for e in events[:-1]]],dtype=torch.long,device=device)
    for i,e in enumerate(events[:-1]):
        x[0,i,:len(e["skills"])]=torch.tensor([vocab.get(str(s),0) for s in e["skills"]],
                                              dtype=torch.long,device=device)
    p=model(x,y)[0].sigmoid().cpu().numpy()
    seen=getattr(model,"train_seen_skills",set(vocab))
    for s,i in vocab.items():
        if s not in seen:p[:,i]=.5
    return p

def build_case(window,t,allowed,state,horizon):
    events=window["events"];target=events[t];meta=allowed[target["qid"]]
    sid=f"{window['window_id']}:{t}"
    sc={"scenario_id":sid,"target_qid":target["qid"],"question":meta["question_text"],
        "target_skills":target["skills"],"target_routes":meta["routes"],
        "state":state,"history_length":t,"window_id":window["window_id"]}
    next_events=events[t:t+horizon+1]
    lab={"scenario_id":sid,"target_response":target["response"],
         "target_skills":target["skills"],"future_error_kcs":sorted({
             k for ev in next_events if ev.get("selected",True) and ev["response"]==0
             for k in ev["skills"]}),"future_window_n":len(next_events),"eval_only":True}
    return sc,lab

class StateView:
    """Lightweight lookup for full retrieval; avoids serializing all KC states."""
    def __init__(self,p,vocab):self.p=p;self.vocab=vocab
    def get(self,key,default=.5):
        i=self.vocab.get(str(key),0)
        return float(self.p[i]) if i else default

def iter_cases(windows,allowed,model,vocab,refs,device,horizon,materialize=False):
    by_window=defaultdict(list)
    for wi,t in refs:by_window[wi].append(t)
    for wi,positions in sorted(by_window.items()):
        w=windows[wi]
        p=window_probabilities(model,vocab,w["events"],device)
        for t in sorted(positions):
            state=StateView(p[t-1],vocab)
            if materialize:state={k:state.get(k) for k in vocab if k!="<PAD>"}
            yield build_case(w,t,allowed,state,horizon)

def make_scenarios(data_dir,checkpoint,output,n=120,min_history=3,
                   future_horizon=3,seed=42,device="cpu",max_per_window=4,split="test"):
    if split not in ("val","test") or min_history<1 or future_horizon<0:
        raise ValueError("Invalid split/history/horizon")
    root=Path(data_dir)
    windows=list(read_jsonl(root/f"{split}.jsonl"))
    allowed={d["doc_id"]:d for d in read_jsonl(root/"corpus.jsonl")}
    model,vocab=load_model(checkpoint,device)
    by_qid=eligible_refs(windows,allowed,min_history)
    refs=select_pairs(windows,by_qid,n,seed,max_per_window)
    pairs=list(iter_cases(windows,allowed,model,vocab,refs,device,future_horizon,True))
    scenarios,labels=map(list,zip(*pairs))
    output=Path(output)
    labels_path=output.with_name("eval_labels_PRIVATE.jsonl" if output.stem=="scenarios"
                                else output.stem+".labels_PRIVATE.jsonl")
    write_jsonl(output,scenarios);write_jsonl(labels_path,labels)
    info={"split":split,"n_selected":len(scenarios),"n_distinct_questions":len({s["target_qid"] for s in scenarios}),
          "eligible_question_ids":len(by_qid),"eligible_contexts":sum(map(len,by_qid.values())),
          "source_windows":len(windows),"windows_represented":len({wi for wi,t in refs}),
          "seed":seed,"min_history":min_history,"future_horizon":future_horizon,
          "max_per_window":max_per_window,"checkpoint_sha256":file_hash(checkpoint),
          "selection":"frequency descending, ID ties, seeded pair within distinct UIDs; no outcomes",
          "selection_is_based_on_qid_frequency_not_target_correctness":True,
          "gold_labels_written_separately":str(labels_path),"no_human_annotations":True}
    write_json(output.with_suffix(".manifest.json"),info)
    return {**info,"n_scenarios":len(scenarios),"evaluation_labels":str(labels_path)}
