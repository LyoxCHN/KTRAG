"""Minimal question-level Deep Knowledge Tracing implementation.

At step t, only (KC_{<t}, response_{<t}) are fed to predict response_t.
For multi-KC items, KC embeddings and KC logits are pooled; no KC is
treated as a separate extra student response.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from .io_utils import read_json, read_jsonl, write_json

class QuestionDKT(nn.Module):
    def __init__(self, n_skills, embedding_dim=32, hidden_dim=64):
        super().__init__()
        self.skill_embeddings = nn.Embedding(n_skills+1, embedding_dim, padding_idx=0)
        self.answer_embeddings = nn.Embedding(2, embedding_dim)
        self.rnn = nn.GRU(embedding_dim * 2, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_skills+1)

    def forward(self, hist_skills, hist_responses):
        # hist_skills [B, time, max_question_kcs], zero padded.
        nonpad = (hist_skills != 0).unsqueeze(-1)
        emb = self.skill_embeddings(hist_skills)
        kcs = (emb * nonpad).sum(dim=2) / nonpad.sum(dim=2).clamp(min=1)
        answers = self.answer_embeddings(hist_responses.long())
        states, _ = self.rnn(torch.cat((kcs, answers), dim=-1))
        return self.head(states)

def make_batch(batch, vocab, device="cpu"):
    pairs = [x["events"] for x in batch if len(x["events"]) >= 2]
    if not pairs:
        raise ValueError("Batch has no sequence with at least two answers")
    max_t = max(len(x)-1 for x in pairs)
    max_k = max(len(e["skills"]) for row in pairs for e in row)
    n = len(pairs)
    prev = torch.zeros(n,max_t,max_k,dtype=torch.long)
    next_k = torch.zeros(n,max_t,max_k,dtype=torch.long)
    prev_y = torch.zeros(n,max_t,dtype=torch.long)
    labels = torch.zeros(n,max_t,dtype=torch.float32)
    valid = torch.zeros(n,max_t,dtype=torch.bool)
    for i, seq in enumerate(pairs):
        for t in range(len(seq)-1):
            prev_y[i,t] = seq[t]["response"]
            labels[i,t] = seq[t+1]["response"]
            for j,kc in enumerate(seq[t]["skills"]):
                if j < max_k: prev[i,t,j] = vocab.get(str(kc),0)
            for j,kc in enumerate(seq[t+1]["skills"]):
                if j < max_k: next_k[i,t,j] = vocab.get(str(kc),0)
            valid[i,t] = bool(seq[t+1].get("selected",True)) and bool(
                (next_k[i,t] != 0).any())
    return (prev.to(device), prev_y.to(device), next_k.to(device),
            labels.to(device), valid.to(device))

def selected_logits(logits, target_kcs):
    mask = (target_kcs != 0)
    picked = torch.gather(logits, 2, target_kcs)
    return (picked * mask).sum(-1) / mask.sum(-1).clamp(min=1)

def evaluate_model(model, rows, vocab, batch_size=32, device="cpu"):
    model.eval()
    all_labels, all_probabilities = [], []
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            features = make_batch(rows[start:start+batch_size],vocab,device)
            p,y,k,target,mask = features
            logits=model(p,y)
            seen=getattr(model,"train_seen_skills",None)
            if seen is not None:
                unseen=[idx for skill,idx in vocab.items() if idx and skill not in seen]
                if unseen:logits[:,:,unseen]=0.
            out = selected_logits(logits,k)
            all_labels.extend(target[mask].cpu().numpy().tolist())
            all_probabilities.extend(out.sigmoid()[mask].cpu().numpy().tolist())
    if not all_labels:
        return {"n":0,"auc":None, "log_loss":None}
    p = np.clip(np.array(all_probabilities),1e-7,1-1e-7)
    y = np.array(all_labels)
    crossentropy = -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
    return {"n":len(y), "auc": float(roc_auc_score(y,p)) if len(set(y))>1 else None,
            "log_loss":float(crossentropy)}

def train(data_dir, output, epochs=5, batch_size=32, embedding_dim=32,
          hidden_dim=64, learning_rate=0.001, seed=42, device="cpu"):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    folder = Path(data_dir)
    vocab = read_json(folder/"vocab.json")
    train_rows = list(read_jsonl(folder/"train.jsonl"))
    val_rows = list(read_jsonl(folder/"val.jsonl"))
    model = QuestionDKT(len(vocab)-1,embedding_dim,hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
    lossfun = nn.BCEWithLogitsLoss(reduction="none")
    seen_in_train = sorted({str(k) for row in train_rows for event in row["events"] for k in event["skills"]})
    model.train_seen_skills=set(seen_in_train)
    history = []
    best = float("inf")
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(f"Refusing to overwrite checkpoint: {output}")
    for epoch in range(epochs):
        model.train()
        random.shuffle(train_rows)
        losses = []
        for start in range(0,len(train_rows),batch_size):
            batch = make_batch(train_rows[start:start+batch_size],vocab,device)
            prev, prev_y, target_skills, target_y, valid = batch
            pred = selected_logits(model(prev,prev_y),target_skills)
            losses_tensor = lossfun(pred,target_y)
            if not bool(valid.any()):
                continue
            loss = losses_tensor[valid].mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val = evaluate_model(model,val_rows,vocab,batch_size,device)
        if not losses:
            raise ValueError("No supervised KT targets after applying selectmasks.")
        record = {"epoch":epoch+1,"training_loss":float(np.mean(losses)),
                  "validation_auc":val["auc"],
                  "validation_log_loss":val["log_loss"],
                  "validation_n":val["n"]}
        history.append(record)
        if val["log_loss"] is not None and val["log_loss"] < best:
            best = val["log_loss"]
            torch.save({"state_dict":model.state_dict(), "vocab":vocab,
                        "embedding_dim":embedding_dim,"hidden_dim":hidden_dim,
                        "seed":seed,"train_seen_skills":seen_in_train,
                        "epochs_requested":epochs,"batch_size":batch_size,
                        "learning_rate":learning_rate,"best_epoch":epoch+1,
                        "trained_on":"question-level prior-event responses"},
                       output)
    if not output.exists():
        raise ValueError("Model checkpoint not saved: invalid validation set")
    write_json(output.with_suffix(".history.json"),history)
    return {"checkpoint":str(output),"best_val_log_loss":best,"history":history}

def load_model(checkpoint, device="cpu"):
    ckpt = torch.load(checkpoint,map_location=device,weights_only=True)
    vocab = ckpt["vocab"]
    model = QuestionDKT(len(vocab)-1,ckpt["embedding_dim"],ckpt["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.train_seen_skills = set(ckpt.get("train_seen_skills", vocab))
    return model,vocab

@torch.no_grad()
def predict_state(model,vocab,history,device="cpu"):
    """Return next-answer probabilities for all skills, from history ONLY."""
    if not history:
        return {k:0.5 for k in vocab if k!="<PAD>"}
    max_k = max(len(event["skills"]) for event in history)
    ks = torch.zeros((1,len(history),max_k),dtype=torch.long,device=device)
    ys = torch.zeros((1,len(history)),dtype=torch.long,device=device)
    for t,event in enumerate(history):
        ys[0,t] = event["response"]
        for j,kc in enumerate(event["skills"]):
            ks[0,t,j] = vocab.get(str(kc),0)
    scores = model(ks,ys)[0,-1].sigmoid().cpu().numpy()
    seen=getattr(model,"train_seen_skills",set(vocab))
    return {key:(float(scores[idx]) if key in seen else 0.5)
            for key,idx in vocab.items() if idx>0}
