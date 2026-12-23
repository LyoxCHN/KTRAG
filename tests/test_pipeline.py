"""Synthetic-only integration and boundary tests for annotation-free study."""
import csv
import json
from pathlib import Path
import pytest
import torch

from ktrag.toy import generate_toy
from ktrag.data import prepare,parse_sequence_row,route_paths,concepts_from_cell
from ktrag.kt import QuestionDKT,make_batch,train
from ktrag.scenarios import make_scenarios
from ktrag.retrieval import Retriever,graph_proximity,MODES
from ktrag.experiment import run
from ktrag.generation import build_prompt
from ktrag.automatic_eval import (
    evaluate,explicit_answer_disclosure,lexical_grounding_proxy)
from ktrag.judge import parse_judge_reply,judge_outputs
from ktrag.export import export
from ktrag.io_utils import read_json,read_jsonl

def test_routes_as_distinct_paths_and_empty_values():
    assert route_paths(["小学数学>加法>进位","小学数学>加法>笔算"])==[
        ["小学数学","加法","进位"],["小学数学","加法","笔算"]]
    assert route_paths(None)==[]
    assert route_paths([["数学","加法"],["数学","减法"]])==[
        ["数学","加法"],["数学","减法"]]
    assert graph_proximity([["数","加法"]],[["数","减法"]])==pytest.approx(.5)

def test_padding_multikc_question_level():
    raw={"uid":"s1","questions":"1,2,-1,3",
         "concepts":"1_2,3,-1,4","responses":"1,0,-1,1"}
    row=parse_sequence_row(raw,"test:0")
    assert len(row["events"])==3
    assert row["events"][0]["skills"]==["1","2"]
    assert concepts_from_cell("-1")==[]
    vocab={"<PAD>":0,"1":1,"2":2,"3":3}
    inputs=[{"events":[{"qid":"q0","skills":["1","2"],"response":1},
                      {"qid":"q1","skills":["3"],"response":0}]}]
    h,y,t,target,mask=make_batch(inputs,vocab)
    assert h.tolist()==[[[1,2]]]
    assert y.tolist()==[[1]]
    assert target.tolist()==[[0.0]]
    assert mask.tolist()==[[True]]
    m=QuestionDKT(3,8,12)
    assert list(m(h,y).shape)==[1,1,4]

def test_target_and_near_duplicate_cannot_leak():
    docs=[
        {"doc_id":"a","question_text":"1+1等于几",
         "text":"1+1等于几 解析 a","skills":["x"],
         "routes":[["数学","加法"]]},
        {"doc_id":"b","question_text":"1+1等于几!",
         "text":"1+1等于几! 解析 b","skills":["x"],
         "routes":[["数学","加法"]]},
        {"doc_id":"c","question_text":"列竖式计算加法",
         "text":"列竖式计算加法","skills":["x"],
         "routes":[["数学","加法"]]},
        {"doc_id":"d","question_text":"计算长方形面积",
         "text":"计算长方形面积","skills":["y"],
         "routes":[["数学","几何"]]},
    ]
    sc={"target_qid":"a","question":"1+1等于几","target_skills":["x"],
        "target_routes":[["数学","加法"]],"state":{"x":.1,"y":.9},
        "history_length":5}
    model=Retriever(docs,toy_dense=True)
    for mode in MODES:
        items=model.retrieve(sc,mode,k=2,pool=2)
        assert {d["doc_id"] for d in items}=={"c","d"}
    with pytest.raises(ValueError):
        model.retrieve(sc,"no_such_mode")
    with pytest.raises(ValueError):
        model.retrieve(sc,"rag",k=4,pool=2)

def test_objective_metrics_boundaries():
    assert explicit_answer_disclosure("答案是12。",12)==1
    assert explicit_answer_disclosure("考虑12与1/2的关系",12)==0
    assert explicit_answer_disclosure("1/2 先试着通分",1)==0
    assert explicit_answer_disclosure("答案为 A。","A")==1
    assert explicit_answer_disclosure("继续思考",None) is None
    assert lexical_grounding_proxy("你好","你好",[]) is None
    scores=parse_judge_reply('{"correctness":2,"scaffolding":2,'
                             '"state_fit":1,"answer_exposure":0}')
    assert scores["correctness"]==2
    with pytest.raises(ValueError):
        parse_judge_reply('{"correctness":9,"scaffolding":2,'
                          '"state_fit":1,"answer_exposure":0}')

def test_generation_prompt_never_uses_future_gold():
    scenario={"question":"2+3等于多少","target_skills":["c"],
              "state":{"c":.25},"target_response":0,"future_error_kcs":["x"]}
    docs=[{"doc_id":"other","text":"同类题讲解"}]
    prompt=build_prompt(scenario,docs,True)[-1]["content"]
    assert "0.25" in prompt
    assert "future_error_kcs" not in prompt
    assert "target_response" not in prompt

def test_full_synthetic_pipeline_without_human_labels(tmp_path):
    src=tmp_path/"synthetic"
    output=tmp_path/"clean"
    generate_toy(src,n_train=20,n_test=7)
    manifest=prepare(src,output)
    assert manifest["is_toy_fixture"] is True
    assert not any(manifest["student_uid_overlap"].values())
    model_file=tmp_path/"model.pt"
    train(output,model_file,epochs=1,batch_size=8,seed=31)
    scenario_file=tmp_path/"scenarios.jsonl"
    info=make_scenarios(output,model_file,scenario_file,
                        n=6,min_history=3,future_horizon=2)
    cases=list(read_jsonl(scenario_file))
    labels=list(read_jsonl(output/"test.jsonl"))
    assert cases
    assert all("target_response" not in s for s in cases)
    assert all("future_error_kcs" not in s for s in cases)
    assert (tmp_path/"eval_labels_PRIVATE.jsonl").is_file()
    generated=tmp_path/"generated.jsonl"
    first=run(output,scenario_file,generated,backend="template",k=2,pool=8)
    assert first["n_outputs"]==len(cases)*len(MODES)
    second=run(output,scenario_file,generated,backend="template",
               k=2,pool=8,resume=True)
    assert second["new_outputs"]==0
    with pytest.raises(ValueError,match="conflict"):
        run(output,scenario_file,generated,backend="template",
            k=3,pool=8,resume=True)
    judge_path=tmp_path/"judge.jsonl"
    judge_outputs(generated,output/"answer_key_EVAL_ONLY.json",
                  judge_path,backend="mock")
    from ktrag.relevance import judge_relevance
    from ktrag.retrieval_eval import evaluate_retrieval
    from ktrag.kt_eval import evaluate_kt
    judge2_path=tmp_path/"judge2.jsonl"
    judge_outputs(generated,output/"answer_key_EVAL_ONLY.json",judge2_path,backend="mock",role="JUDGE2")
    rel_path=tmp_path/"relevance.jsonl"
    judge_relevance(generated,rel_path,backend="mock")
    full=evaluate_retrieval(output,model_file,tmp_path/"full.json",pool=8)
    assert full["all_eligible_contexts"] and full["n_contexts"]>len(cases)
    val=evaluate_retrieval(output,model_file,tmp_path/"val.json",split="val",pool=8,sample_n=2,sensitivity=True)
    assert val["split"]=="val"
    kt=evaluate_kt(output,model_file,tmp_path/"kt.json")
    assert kt["question_level"]["n"]>0
    metrics_path=tmp_path/"metrics.json"
    metrics=evaluate(output,scenario_file,
                     tmp_path/"eval_labels_PRIVATE.jsonl",generated,
                     metrics_path,judge_path=judge_path,checkpoint=model_file,
                     judge2_path=judge2_path,relevance_path=rel_path)
    assert metrics["used_human_or_expert_labels"] is False
    assert metrics["status"]=="synthetic_or_partial"
    assert metrics["n_scenarios"]==len(cases)
    assert all(c in metrics["conditions"] for c in MODES)
    assert "retrieval_vs_prompt" in metrics["paired_bootstrap"]
    assert metrics["agreement"]["correctness"]["exact_agreement"]==1
    assert "independent_relevance_mean" in metrics["conditions"]["rag"]
    with pytest.raises(ValueError,match="not export"):
        export(metrics_path,tmp_path/"fake_results.tex")
    assert not (tmp_path/"fake_results.tex").exists()

def test_split_overlap_detected(tmp_path):
    src=tmp_path/"raw"
    generate_toy(src,n_train=30,n_test=6)
    traincsv=src/"question_level/train_valid_sequences_quelevel.csv"
    testcsv=src/"question_level/test_quelevel.csv"
    with traincsv.open(encoding="utf-8") as fh:
        trainrows=list(csv.DictReader(fh))
    with testcsv.open(encoding="utf-8") as fh:
        testrows=list(csv.DictReader(fh))
    testrows[0]["uid"]=trainrows[0]["uid"]
    with testcsv.open("w",encoding="utf-8",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(testrows[0]))
        writer.writeheader();writer.writerows(testrows)
    with pytest.raises(ValueError,match="overlap"):
        prepare(src,tmp_path/"prepared")


def test_selectmasks_history_only_not_training_targets():
    raw={"uid":"z","questions":"1,2,3","concepts":"1,2,3",
         "responses":"1,0,1","selectmasks":"1,-1,1"}
    row=parse_sequence_row(raw,"masked:test")
    assert [e["selected"] for e in row["events"]]==[True,False,True]
    vocab={"<PAD>":0,"1":1,"2":2,"3":3}
    _,_,_,_,mask=make_batch([row],vocab)
    assert mask.tolist()==[[False,True]]
