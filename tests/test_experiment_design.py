import json
import pytest
from ktrag.retrieval import Retriever,RankingConfig,pool_ceiling,MODES
from ktrag.statistics import cluster_ci
from ktrag.judge import judge_messages,check_family,parse_judge_reply
from ktrag.relevance import relevance_messages
from ktrag.scenarios import select_pairs
from ktrag.calibration import question_probability,probability_metrics

def fixture():
    docs=[{"doc_id":str(i),"question_text":q,"text":q+" 讲解","skills":ks,"routes":routes}
          for i,(q,ks,routes) in enumerate([
              ("分数加法怎样计算",["a"],[["数","分数"]]),
              ("分数比较大小",["b"],[["数","分数"]]),
              ("计算分数的和",["a","b"],[["数","分数"]]),
              ("长方形周长",["c"],[["形","周长"]]),
              ("整数加法",["a"],[["数","整数"]])])]
    sc={"target_qid":"other","question":"怎样计算分数加法","target_skills":["a","b"],
        "target_routes":[["数","分数"]],"state":{"a":.1,"b":.9,"c":.5}}
    return docs,sc

def test_controls_and_fixed_r():
    docs,sc=fixture()
    r=Retriever(docs,toy_dense=True)
    a,pool=r.rank_all(sc,k=3,pool=5)
    b,_=r.rank_all({**sc,"state":{"a":.99,"b":.01,"c":.99}},k=3,pool=5)
    ids=lambda items:[d["doc_id"] for d in items]
    assert ids(a["rag"])==ids(a["kt_prompt"])
    assert ids(a["kt_retrieval"])==ids(a["kt_retrieval_prompt"])
    assert ids(a["concept_only"])==ids(b["concept_only"])
    assert ids(a["full_concept_only"])==ids(b["full_concept_only"])
    for d in a["full_fixed_r"]:
        assert d["score"]==pytest.approx(.75*d["semantic"]+.25*d["state_need"]+.1*d["taxonomy_similarity"],abs=1e-7)
    assert pool_ceiling(pool,["a","b"],3)==1
    assert pool_ceiling([{"skills":["a"]},{"skills":["b"]}],["a","b","c"],1)==pytest.approx(1/3)

def test_blinding_and_family():
    r={"question":"2+2","feedback":"先想加法","target_state":{"a":.2},
       "retrieved":[{"text":"SECRET_EVIDENCE"}],"mode":"SECRET_MODE",
       "model_used":"deepseek-v4-pro","model_family":"deepseek"}
    msg=json.dumps(judge_messages(r,{"answer":4}),ensure_ascii=False)
    assert "SECRET_EVIDENCE" not in msg and "SECRET_MODE" not in msg and "deepseek" not in msg
    assert check_family("qwen-test","qwen",[r])=="qwen"
    with pytest.raises(ValueError):check_family("deepseek-flash","deepseek",[r])
    with pytest.raises(ValueError):check_family("deepseek-flash","qwen",[r])
    assert parse_judge_reply('{"correctness":4,"scaffolding":3,"state_fit":2,"answer_exposure":1}')["correctness"]==4
    assert "target_skills" not in json.dumps(relevance_messages("q","example"))

def test_bootstrap_and_calibration():
    out=cluster_ci({"q1":(2,2),"q2":(0,1)},draws=2000)
    assert out["mean"]==pytest.approx(2/3)
    assert out["n_question_clusters"]==2 and out["draws"]==2000
    with pytest.raises(ValueError):cluster_ci({"q":(1,1)},draws=800)
    assert question_probability({"state":{"a":.9,"b":.1},"target_skills":["a","b"]})==pytest.approx(.5)
    assert probability_metrics([0,1],[.1,.9])["brier"]==pytest.approx(.01)

def test_pairs_distinct_users_and_exact_count():
    windows=[{"uid":"a"},{"uid":"a"},{"uid":"b"},{"uid":"c"}]
    refs=select_pairs(windows,{"q":[(0,1),(1,2),(2,1),(3,1)]},2,42,4)
    assert len(refs)==2 and len({windows[wi]["uid"] for wi,t in refs})==2
    with pytest.raises(ValueError):select_pairs(windows,{"q":[(0,1),(1,2)]},2,42,4)
