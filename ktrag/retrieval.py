"""Fixed lexical pool, controlled rerankers, and optional dense retrieval."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .io_utils import normalize_question

ORIGINAL_MODES=("rag","kt_prompt","kt_retrieval","kt_retrieval_prompt","full")
MODES=ORIGINAL_MODES+("concept_only","concept_only_prompt","full_concept_only",
                     "full_fixed_r","kc_boost","dense")
PROMPT_MODES={"kt_prompt","kt_retrieval_prompt","full","concept_only_prompt",
              "full_concept_only","full_fixed_r"}
CONTRASTS={
    "retrieval_vs_prompt":("kt_retrieval_prompt","kt_prompt"),
    "prompt_only_vs_rag":("kt_prompt","rag"),
    "prompt_given_kt_retrieval":("kt_retrieval_prompt","kt_retrieval"),
    "kt_vs_concept":("kt_retrieval","concept_only"),
    "kt_vs_concept_same_prompt":("kt_retrieval_prompt","concept_only_prompt"),
    "full_kt_vs_concept":("full","full_concept_only"),
    "taxonomy_ablation":("full","kt_retrieval_prompt"),
    "route_fixed_text_weight":("full_fixed_r","kt_retrieval_prompt"),
    "text_reweighting":("full","full_fixed_r"),
    "full_vs_rag":("full","rag"),
    "kc_boost_vs_rag":("kc_boost","rag"),
    "dense_vs_rag":("dense","rag"),
}
@dataclass(frozen=True)
class RankingConfig:
    w_r:float=.65
    w_m:float=.25
    w_g:float=.10
    discount:float=.35
    near_dup:float=.97
    constant:float=.5
    kc_boost:float=.25
    def __post_init__(self):
        if min(self.w_r,self.w_m,self.w_g)<0 or abs(self.w_r+self.w_m+self.w_g-1)>1e-8:
            raise ValueError("Full weights must be nonnegative and sum to 1")
        if not all(0<=x<=1 for x in (self.discount,self.constant,self.kc_boost)):
            raise ValueError("discount, constant and boost must be in [0,1]")
        if not 0<self.near_dup<=1: raise ValueError("invalid near-duplicate threshold")

def graph_proximity(paths_a,paths_b):
    highest=0.
    for a in paths_a or []:
        for b in paths_b or []:
            if not a or not b: continue
            common=0
            for x,y in zip(a,b):
                if x!=y: break
                common+=1
            highest=max(highest,common/max(len(a),len(b)))
    return float(highest)


def _cached_corpus_embeddings(encoder, documents, model, revision, device):
    import hashlib
    import json
    import os
    import tempfile
    from pathlib import Path
    from importlib.metadata import version

    cache_dir = Path(os.environ.get(
        "KTRAG_DENSE_CACHE",
        str(Path(__file__).resolve().parents[1] / "workspace" / "dense_cache")
    ))

    spec = {
        "schema": 1,
        "model": model,
        "revision": revision,
        "device": str(device),
        "normalize_embeddings": True,
        "versions": {p: version(p) for p in (
            "sentence-transformers", "transformers", "torch", "numpy"
        )},
        "documents": [(d["doc_id"], d["text"]) for d in documents],
    }

    key = hashlib.sha256(
        json.dumps(spec, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    cache_path = cache_dir / (key + ".npy")

    if cache_path.is_file():
        try:
            matrix = np.load(cache_path, allow_pickle=False)
            if (matrix.ndim == 2
                    and matrix.shape[0] == len(documents)
                    and matrix.shape[1] > 0
                    and np.issubdtype(matrix.dtype, np.floating)
                    and np.isfinite(matrix).all()):
                print(f"[Dense cache] Loaded: {cache_path}", flush=True)
                return matrix
        except (OSError, ValueError, EOFError):
            pass

    print("[Dense cache] Encoding corpus...", flush=True)

    matrix = encoder.encode(
        [d["text"] for d in documents],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    tmp_path = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache_dir, suffix=".tmp", delete=False
        ) as f:
            tmp_path = Path(f.name)
            np.save(f, matrix, allow_pickle=False)

        os.replace(tmp_path, cache_path)
        print(f"[Dense cache] Saved: {cache_path}", flush=True)

    except OSError as exc:
        print(f"[Dense cache] Save failed: {exc}", flush=True)

    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return matrix


class Retriever:
    def __init__(self,documents,config=None,dense_model="",dense_revision="",
                 dense_device="cpu",toy_dense=False):
        if len(documents)<4: raise ValueError("Need at least four text documents")
        self.documents=sorted(documents,key=lambda d:d["doc_id"])
        if len({d["doc_id"] for d in self.documents})!=len(self.documents):
            raise ValueError("Duplicate document IDs")
        self.config=config or RankingConfig()
        self.normalized=[normalize_question(d["question_text"]) for d in self.documents]
        self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(2,4),
                                        max_features=60000,sublinear_tf=True,dtype=np.float32)
        self.matrix=self.vectorizer.fit_transform(d["text"] for d in self.documents)
        self.encoder=None
        self.dense_matrix=None
        self.toy_dense=toy_dense
        self.dense_info={"model":dense_model or None,"revision":dense_revision or None,
                         "toy_dense":toy_dense,"device":dense_device}
        if dense_model:
            import re
            if not re.fullmatch(r"[0-9a-fA-F]{40}",dense_revision):
                raise ValueError("Pin dense model revision to a 40-character commit SHA")
            from sentence_transformers import SentenceTransformer
            self.encoder=SentenceTransformer(dense_model,revision=dense_revision,
                                             device=dense_device,trust_remote_code=False)
            self.dense_matrix = _cached_corpus_embeddings(
                self.encoder, self.documents, dense_model,
                dense_revision, dense_device
            )
        self._pool=lru_cache(maxsize=16384)(self._pool_uncached)
        self._dense_global=lru_cache(maxsize=16384)(self._dense_global_uncached)
        self._static=lru_cache(maxsize=16384)(self._static_uncached)

    def _pool_uncached(self,qid,question,pool,near_dup):
        query=self.vectorizer.transform([question])
        sims=(self.matrix@query.T).toarray().ravel()
        norm=normalize_question(question)
        # Documents are ID-sorted; stable ties preserve deterministic ordering.
        order=np.argsort(-sims,kind="stable")
        indices=[]
        for i in order:
            i=int(i)
            if self.documents[i]["doc_id"]==qid or self.normalized[i]==norm: continue
            # quick_ratio is an upper bound, avoiding costly exact matches for dissimilar texts.
            matcher=SequenceMatcher(None,self.normalized[i],norm)
            if matcher.quick_ratio()>=near_dup and matcher.ratio()>=near_dup: continue
            indices.append(i)
            if len(indices)==pool: break
        if self.encoder is not None:
            q=self.encoder.encode([question],normalize_embeddings=True,convert_to_numpy=True)[0]
            dense=self.dense_matrix[indices]@q
        elif self.toy_dense:
            dense=sims[indices] # deliberately not a real dense model
        else:
            dense=None
        return tuple(indices),sims[indices],dense

    def _dense_global_uncached(self,qid,question,k,near_dup):
        if self.encoder is None:return None
        q=self.encoder.encode([question],normalize_embeddings=True,convert_to_numpy=True)[0]
        sims=self.dense_matrix@q
        norm=normalize_question(question)
        found=[]
        for i in np.argsort(-sims,kind="stable"):
            i=int(i)
            if self.documents[i]["doc_id"]==qid or self.normalized[i]==norm:continue
            matcher=SequenceMatcher(None,self.normalized[i],norm)
            if matcher.quick_ratio()>=near_dup and matcher.ratio()>=near_dup:continue
            found.append(i)
            if len(found)==k:break
        if len(found)<k:raise ValueError("Insufficient dense candidates")
        return tuple(found)

    def dense_global(self,scenario,k=3):
        ids=self._dense_global(str(scenario["target_qid"]),scenario["question"],k,self.config.near_dup)
        return [self.documents[i] for i in ids] if ids is not None else None

    def _static_uncached(self,ids,target,routes):
        target=set(target)
        result=[]
        for i in ids:
            d=self.documents[i]
            shared=target.intersection(d["skills"])
            g=graph_proximity(routes,d.get("routes"))
            ks=tuple(sorted(shared)) if shared else tuple(d["skills"]) if g>0 else ()
            result.append((g,bool(shared),ks))
        return tuple(result)

    def candidates(self,scenario,pool=40,k=3,strict=False,config=None):
        cfg=config or self.config
        if not 1<=k<=pool: raise ValueError("Require 1 <= k <= pool")
        ids,sem,dense=self._pool(str(scenario["target_qid"]),scenario["question"],pool,cfg.near_dup)
        if len(ids)<(pool if strict else k):
            raise ValueError(f"Only {len(ids)} eligible candidates; require {pool if strict else k}")
        state=scenario.get("state",{})
        graph=[];overlap=[];need=[];concept=[]
        static=self._static(ids,tuple(sorted(set(scenario["target_skills"]))),
                            tuple(tuple(r) for r in scenario.get("target_routes",[])))
        for g,shared,ks in static:
            affinity=1. if shared else (cfg.discount if ks else 0.)
            graph.append(g);overlap.append(shared)
            need.append(affinity*sum(1-float(state.get(str(k),.5)) for k in ks)/len(ks) if ks else 0.)
            concept.append(affinity*cfg.constant)
        return ids,sem,dense,np.asarray(graph),np.asarray(overlap),np.asarray(need),np.asarray(concept)

    def rank_all(self,scenario,k=3,pool=40,modes=MODES,strict=False,config=None,compact=False):
        cfg=config or self.config
        ids,r,d,g,o,m,c=self.candidates(scenario,pool,k,strict,cfg)
        # Fixed-R route variant deliberately has raw weights summing to 1.10;
        # normalizing all three by 1.10 would leave ranks identical.
        r0=cfg.w_r+cfg.w_g
        scores={"rag":r,"kt_prompt":r,
                "kt_retrieval":r0*r+cfg.w_m*m,
                "kt_retrieval_prompt":r0*r+cfg.w_m*m,
                "full":cfg.w_r*r+cfg.w_m*m+cfg.w_g*g,
                "concept_only":r0*r+cfg.w_m*c,
                "concept_only_prompt":r0*r+cfg.w_m*c,
                "full_concept_only":cfg.w_r*r+cfg.w_m*c+cfg.w_g*g,
                "full_fixed_r":r0*r+cfg.w_m*m+cfg.w_g*g,
                "kc_boost":(1-cfg.kc_boost)*r+cfg.kc_boost*o,
                "dense":d}
        out={}
        for mode in modes:
            if mode not in scores: raise ValueError("Unknown experiment mode: "+mode)
            s=scores[mode]
            if s is None: raise ValueError("Dense baseline requires --dense-model and --dense-revision")
            order=sorted(range(len(ids)),key=lambda j:(-round(float(s[j]),7),
                                                        self.documents[ids[j]]["doc_id"]))[:k]
            out[mode]=[
                {"doc_id":self.documents[ids[j]]["doc_id"],
                 "skills":self.documents[ids[j]]["skills"],"rank":rank,
                 **({} if compact else {
                     "text":self.documents[ids[j]]["text"],
                     "question_text":self.documents[ids[j]]["question_text"],
                     "routes":self.documents[ids[j]].get("routes",[]),
                     "score":round(float(s[j]),7),"semantic":float(r[j]),
                     "state_need":float(m[j]),"concept_need":float(c[j]),
                     "taxonomy_similarity":float(g[j])})}
                for rank,j in enumerate(order,1)]
        return out,[self.documents[i] for i in ids]

    def retrieve(self,scenario,mode,k=3,pool=40):
        return self.rank_all(scenario,k,pool,(mode,))[0][mode]

def pool_ceiling(candidates,target,k=3):
    """Exact maximum coverage among <= k docs via deduplicated KC bitmasks."""
    target=set(target)
    if not target: return None
    bits={s:1<<i for i,s in enumerate(sorted(target))}
    masks={sum(bits[s] for s in set(d["skills"])&target) for d in candidates}
    masks.discard(0)
    if not masks:return 0.
    full=(1<<len(bits))-1
    # Remove masks contained in another mask; they cannot improve maximum coverage.
    masks=[m for m in masks if not any(m!=n and m|n==n for n in masks)]
    reachable={0}
    for _ in range(k):
        reachable={a|b for a in reachable for b in masks}
        if full in reachable:return 1.
    return max(x.bit_count() for x in reachable)/len(bits)
