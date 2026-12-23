from pathlib import Path
from .io_utils import read_jsonl,read_json,write_json
from .kt import load_model
from .scenarios import window_probabilities,StateView
from .calibration import probability_metrics,question_probability
from .provenance import file_hash

def evaluate_kt(data,checkpoint,output,device="cpu",benchmark_file=""):
    root=Path(data);model,vocab=load_model(checkpoint,device)
    y=[];p=[];sy=[];sp=[];my=[];mp=[];windows=0;unknown=0
    for w in read_jsonl(root/"test.jsonl"):
        windows+=1;events=w["events"]
        probs=window_probabilities(model,vocab,events,device)
        for t,e in enumerate(events[1:],1):
            if not e.get("selected",True):continue
            if not any(vocab.get(k,0) for k in e["skills"]):continue
            state=StateView(probs[t-1],vocab)
            y.append(e["response"]);p.append(question_probability({"state":state,"target_skills":e["skills"]}))
            for k in e["skills"]:
                unknown+=k not in model.train_seen_skills
                if len(e["skills"])==1:sy.append(e["response"]);sp.append(state.get(k))
                else:my.append(e["response"]);mp.append(state.get(k))
    result={"dataset":read_json(root/"manifest.json")["dataset"],"n_windows":windows,
            "question_level":probability_metrics(y,p),"single_KC":probability_metrics(sy,sp),
            "multi_KC_repeated_question_label_proxy":probability_metrics(my,mp),
            "unseen_KC_assignments":unknown,"checkpoint_sha256":file_hash(checkpoint),
            "benchmark_comparison":[],"notes":["Single-KC calibration measures response prediction, not mastery.",
              "Multi-KC calibration repeats a question label and is only a proxy.",
              "Unseen train KCs use probability 0.5; question prediction pools logits."]}
    if benchmark_file:
        for row in read_json(benchmark_file):
            for field in ("model","dataset","auc","source","protocol"):
                if field not in row:raise ValueError("Benchmark entry missing "+field)
            if not isinstance(row["auc"],(float,int)) or not 0<=row["auc"]<=1:
                raise ValueError("Invalid benchmark AUC")
            if row["dataset"]!="XES3G5M":raise ValueError("Benchmark dataset mismatch")
            result["benchmark_comparison"].append({**row,
                "auc_difference":result["question_level"]["auc"]-row["auc"] if result["question_level"]["auc"] is not None else None,
                "caution":"Check split, question/KC granularity and aggregation before comparison."})
    write_json(output,result);return result
