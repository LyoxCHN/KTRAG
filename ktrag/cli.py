"""KTRAG experiment CLI."""
import argparse,json,os
from .toy import generate_toy
from .data import prepare
from .kt import train
from .scenarios import make_scenarios
from .experiment import run
from .judge import judge_outputs
from .relevance import judge_relevance
from .automatic_eval import evaluate
from .retrieval_eval import evaluate_retrieval
from .kt_eval import evaluate_kt
from .export import export

def main(argv=None):
    p=argparse.ArgumentParser(prog="python -m ktrag.cli")
    subs=p.add_subparsers(dest="command",required=True)
    def sub(name,help,required=()):
        a=subs.add_parser(name,help=help)
        for arg in required:a.add_argument("--"+arg,required=True)
        return a
    def integer(a,name,default):a.add_argument("--"+name,type=int,default=default)
    def seed(a):integer(a,"seed",42)
    def device(a):a.add_argument("--device",default="cpu")
    def dense(a):
        a.add_argument("--dense-model",default=os.environ.get("DENSE_MODEL",""))
        a.add_argument("--dense-revision",default=os.environ.get("DENSE_REVISION",""))
        a.add_argument("--dense-device",default="cpu")
    def budgets(a):integer(a,"pool",40);integer(a,"k",3)
    def histories(a):integer(a,"min-history",3);integer(a,"future-horizon",3)
    def judge_args(a):
        a.add_argument("--judge-model",default="");a.add_argument("--model-family",default="")
        a.add_argument("--base-url",default="");a.add_argument("--role",choices=["JUDGE","JUDGE2"],default="JUDGE")
        a.add_argument("--backend",choices=["openai_compatible","mock"],default="openai_compatible")
        a.add_argument("--resume",action="store_true");integer(a,"max-tokens",4096);seed(a)
    a=sub("toy","Synthetic fixture only",("out",))
    integer(a,"train-students",42);integer(a,"test-students",18)
    a=sub("prepare","Prepare official XES3G5M",("data","out"))
    integer(a,"max-rows",0);integer(a,"max-events",200)
    a=sub("train","Train question-level DKT",("data","out"))
    integer(a,"epochs",8);integer(a,"batch-size",32);seed(a);device(a)
    a=sub("scenarios","Exact paired same-question contexts",("data","checkpoint","out"))
    integer(a,"n",120);histories(a);seed(a);device(a);integer(a,"max-per-window",4)
    a.add_argument("--split",choices=["val","test"],default="test")
    a=sub("retrieval-eval","LLM-free full retrieval / validation sensitivity",("data","checkpoint","out"))
    a.add_argument("--split",choices=["val","test"],default="test")
    a.add_argument("--sensitivity",action="store_true");integer(a,"sample-n",0)
    histories(a);budgets(a);seed(a);device(a);dense(a);integer(a,"draws",2000)
    a=sub("kt-eval","Full-test KT calibration",("data","checkpoint","out"))
    device(a);a.add_argument("--benchmark-file",default="")
    a=sub("run","11 paired hint-generation conditions",("data","scenarios","out"))
    a.add_argument("--backend",choices=["template","openai_compatible"],default="template")
    a.add_argument("--model",default="");a.add_argument("--model-family",default="")
    a.add_argument("--base-url",default="");a.add_argument("--temperature",type=float,default=0.)
    integer(a,"max-tokens",4096);budgets(a);seed(a);dense(a);integer(a,"max-scenarios",0)
    a.add_argument("--resume",action="store_true")
    a=sub("judge","Evidence-blind independent model ratings",("run","answers","out"))
    judge_args(a)
    a=sub("relevance","KC-blind independent retrieval relevance",("run","out"))
    judge_args(a)
    a=sub("auto-eval","Aggregate paired metrics and agreement",("data","scenarios","labels","run","out"))
    a.add_argument("--checkpoint",default="");a.add_argument("--judge-file",default="")
    a.add_argument("--judge2-file",default="");a.add_argument("--relevance-file",default="")
    seed(a);integer(a,"draws",2000)
    a=sub("export","Export real results to TeX and CSV",("metrics","out"))
    a.add_argument("--full-retrieval",default="");a.add_argument("--sensitivity",default="")
    a.add_argument("--kt-metrics",default="")
    args=p.parse_args(argv);c=args.command
    if c=="toy":result=generate_toy(args.out,args.train_students,args.test_students)
    elif c=="prepare":result=prepare(args.data,args.out,args.max_rows,args.max_events)
    elif c=="train":result=train(args.data,args.out,epochs=args.epochs,batch_size=args.batch_size,seed=args.seed,device=args.device)
    elif c=="scenarios":result=make_scenarios(args.data,args.checkpoint,args.out,args.n,args.min_history,
        args.future_horizon,args.seed,args.device,args.max_per_window,args.split)
    elif c=="retrieval-eval":result=evaluate_retrieval(args.data,args.checkpoint,args.out,
        split=args.split,min_history=args.min_history,horizon=args.future_horizon,pool=args.pool,k=args.k,
        seed=args.seed,draws=args.draws,device=args.device,dense_model=args.dense_model,
        dense_revision=args.dense_revision,dense_device=args.dense_device,sample_n=args.sample_n,
        sensitivity=args.sensitivity)
    elif c=="kt-eval":result=evaluate_kt(args.data,args.checkpoint,args.out,args.device,args.benchmark_file)
    elif c=="run":result=run(args.data,args.scenarios,args.out,backend=args.backend,model=args.model,
        base_url=args.base_url,k=args.k,pool=args.pool,max_scenarios=args.max_scenarios,seed=args.seed,
        resume=args.resume,model_family=args.model_family,temperature=args.temperature,max_tokens=args.max_tokens,
        dense_model=args.dense_model,dense_revision=args.dense_revision,dense_device=args.dense_device)
    elif c=="judge":result=judge_outputs(args.run,args.answers,args.out,model=args.judge_model,
        base_url=args.base_url,seed=args.seed,resume=args.resume,backend=args.backend,
        model_family=args.model_family,role=args.role,max_tokens=args.max_tokens)
    elif c=="relevance":result=judge_relevance(args.run,args.out,model=args.judge_model,
        base_url=args.base_url,model_family=args.model_family,seed=args.seed,resume=args.resume,
        backend=args.backend,role=args.role,max_tokens=args.max_tokens)
    elif c=="auto-eval":
        result=evaluate(args.data,args.scenarios,args.labels,args.run,args.out,
            judge_path=args.judge_file or None,checkpoint=args.checkpoint or None,seed=args.seed,
            judge2_path=args.judge2_file or None,relevance_path=args.relevance_file or None,draws=args.draws)
        result={k:result[k] for k in ("status","dataset","n_scenarios","n_distinct_questions","n_ECR")}
    elif c=="export":result=export(args.metrics,args.out,args.full_retrieval,args.sensitivity,args.kt_metrics)
    else:raise AssertionError(c)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
if __name__=="__main__":main()
