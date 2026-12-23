"""Export real-run tables only; no placeholder or synthetic paper numbers."""
import csv
from pathlib import Path
from .io_utils import read_json
from .retrieval import MODES,CONTRASTS
NAMES={"rag":"RAG","kt_prompt":"KT-P","kt_retrieval":"KT-R",
       "kt_retrieval_prompt":"KT-R+P","full":"Full","concept_only":"Concept-only",
       "concept_only_prompt":"Concept-only+P","full_concept_only":"Full concept-only+P",
       "full_fixed_r":"Full fixed-R","kc_boost":"KC boost","dense":"Dense (shared pool)"}
def fmt(obj):
    if not obj or obj.get("mean") is None:return "--"
    mean=f'{obj["mean"]:.3f}'
    ci=obj.get("ci95")
    return mean+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
def export(metrics_path,output,full_retrieval="",sensitivity="",kt_metrics=""):
    metrics=read_json(metrics_path)
    if metrics.get("status")!="real_completed":
        raise ValueError("Will not export synthetic or incomplete metrics as paper results")
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    sections=[]
    def table(title,cols,rows):
        return ("% "+title+"\n\\begin{tabular}{l"+"c"*len(cols)+"}\n\\toprule\n"
                +"Method & "+" & ".join(cols)+r" \\"+"\n\\midrule\n"
                +"\n".join(" & ".join(row)+r" \\" for row in rows)
                +"\n\\bottomrule\n\\end{tabular}\n")
    lookup=metrics["metrics_with_ci"]
    def mode_table(title,fields,labels,lookup,prefix=""):
        return table(title,labels,[[NAMES[m]]+[fmt(lookup.get(prefix+m+"/"+f)) for f in fields] for m in MODES])
    sections.append(mode_table("Sample retrieval; question-cluster 95% CIs",
        ["TCR@3","ECR@3","Top1"],["TCR@3","ECR@3","Top-1"],lookup))
    sections.append(mode_table("Independent relevance (0--4 and precision >=3)",
        ["independent_relevance_mean","independent_relevance_precision","independent_relevance_top1"],
        ["Rel.","P@3","Top-1 rel."],lookup))
    for prefix in ("judge1_","judge2_","judge_mean_"):
        sections.append(mode_table(prefix+" hint quality (0--4); exposure lower is better",
            [prefix+x for x in ("correctness","scaffolding","state_fit","answer_exposure")],
            ["Correct.","Scaffold","Fit","Exposure"],lookup))
    sections.append(table("Paired contrasts; question-cluster 95% CIs",
        ["TCR@3","ECR@3","Fit"],[[name.replace("_",r"\_")]+
            [fmt(lookup.get("contrast/"+name+"/"+f)) for f in ("TCR@3","ECR@3","judge_mean_state_fit")]
            for name in CONTRASTS]))
    sections.append(table("Inter-model agreement (quadratic weighted kappa)",
        ["Kappa","Exact","Within 1","MAE"],[[name.replace("_",r"\_")]+
            [f"{obj[k]:.3f}" if obj.get(k) is not None else "--" for k in
             ("quadratic_weighted_kappa","exact_agreement","within_one","mean_absolute_difference")]
            for name,obj in metrics["agreement"].items()]))
    if full_retrieval:
        full=read_json(full_retrieval)
        if full.get("status")!="retrieval_only" or full.get("split")!="test" or not full.get("all_eligible_contexts"):
            raise ValueError("Full retrieval report is not a real full-test run")
        sections.append(mode_table("Full eligible test retrieval",["TCR@3","ECR@3","Top1","ceiling_gap"],
            ["TCR@3","ECR@3","Top-1","Gap"],full["metrics"],"default/"))
        sections.append(table("Full test pool ceiling and global dense (outside fixed pool)",
            ["TCR@3","ECR@3","Top-1"],[
                ["Pool ceiling",fmt(full["metrics"].get("default/pool_ceiling/TCR@3")),"--","--"],
                ["Dense global"]+[fmt(full["metrics"].get("default/dense_global/"+m)) for m in
                                  ("TCR@3","ECR@3","Top1")]]))
    if kt_metrics:
        kt=read_json(kt_metrics)
        if kt.get("dataset")!=metrics.get("dataset"):raise ValueError("KT dataset mismatch")
        def kt_row(name,obj):
            return [name]+[f"{obj[m]:.4f}" if obj.get(m) is not None else "--" for m in
                            ("auc","log_loss","brier","ece")]
        sections.append(table("KT calibration; multi-KC labels are proxies",
            ["AUC","Log loss","Brier","ECE"],[
                kt_row("Selected contexts",metrics["kt_on_selected_scenarios"]),
                kt_row("Full test",kt["question_level"]),
                kt_row("Single KC",kt["single_KC"]),
                kt_row("Multi-KC proxy",kt["multi_KC_repeated_question_label_proxy"])]))
    output.write_text("% Generated from real metrics; include individual tabular blocks as needed.\n"
        +"% Verify table widths and denominators before camera-ready submission.\n\n"+"\n".join(sections),encoding="utf-8")
    # Machine-readable tables include exact denominators and intervals.
    csv_path=output.with_suffix(".csv")
    with csv_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["scope","metric","mean","ci_low","ci_high","n","question_clusters"])
        sources=[("sample",lookup)]
        if full_retrieval:sources.append(("full_test",full["metrics"]))
        if sensitivity:
            val=read_json(sensitivity)
            if val.get("split")!="val" or val.get("status")!="retrieval_only":
                raise ValueError("Invalid validation sensitivity report")
            sources.append(("validation_sensitivity",val["metrics"]))
        for scope,values in sources:
            for name,obj in sorted(values.items()):
                ci=obj.get("ci95") or [None,None]
                w.writerow([scope,name,obj.get("mean"),*ci,obj.get("n"),obj.get("n_question_clusters")])
    return {"tex":str(output),"csv":str(csv_path)}
