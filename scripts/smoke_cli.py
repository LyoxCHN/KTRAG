"""Exercise every CLI stage using temporary, explicitly synthetic inputs."""
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
import io,json
from ktrag.cli import main
def run(*args):
    with redirect_stdout(io.StringIO()):main([str(x) for x in args])
def smoke():
    with TemporaryDirectory(prefix="ktrag_smoke_") as tmp:
        p=Path(tmp);raw=p/"raw";data=p/"data";ck=p/"dkt.pt";sc=p/"scenarios.jsonl"
        generated=p/"run.jsonl";j1=p/"j1.jsonl";j2=p/"j2.jsonl";rel=p/"rel.jsonl"
        run("toy","--out",raw,"--train-students",24,"--test-students",8)
        run("prepare","--data",raw,"--out",data)
        run("train","--data",data,"--out",ck,"--epochs",1,"--batch-size",8)
        run("scenarios","--data",data,"--checkpoint",ck,"--out",sc,"--n",6)
        run("retrieval-eval","--data",data,"--checkpoint",ck,"--out",p/"full.json","--pool",8)
        run("retrieval-eval","--data",data,"--checkpoint",ck,"--out",p/"val.json","--pool",8,
            "--split","val","--sample-n",2,"--sensitivity")
        run("kt-eval","--data",data,"--checkpoint",ck,"--out",p/"kt.json")
        run("run","--data",data,"--scenarios",sc,"--out",generated,"--pool",8)
        for role,out in (("JUDGE",j1),("JUDGE2",j2)):
            run("judge","--run",generated,"--answers",data/"answer_key_EVAL_ONLY.json",
                "--out",out,"--backend","mock","--role",role)
        run("relevance","--run",generated,"--out",rel,"--backend","mock")
        run("auto-eval","--data",data,"--scenarios",sc,"--labels",p/"eval_labels_PRIVATE.jsonl",
            "--run",generated,"--judge-file",j1,"--judge2-file",j2,"--relevance-file",rel,
            "--out",p/"metrics.json")
        m=json.loads((p/"metrics.json").read_text())
        assert m["status"]=="synthetic_or_partial" and len(m["conditions"])==11
        print("PASS: synthetic-only CLI pipeline; no research results produced.")
if __name__=="__main__":smoke()
