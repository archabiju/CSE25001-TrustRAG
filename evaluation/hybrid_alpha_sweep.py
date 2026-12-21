"""Grid search over the hybrid FAISS + BM25 fusion weight alpha.

    python evaluation/hybrid_alpha_sweep.py

Uses the BM25 index, Agreement@5 and gold-source Recall@5 from
run_trustrag_opt_variability.py and its fusion rule:
    fused = alpha * dense_cosine + (1 - alpha) * bm25 / max(bm25)
on the saved data/index and evaluation/test_set.json. alpha = 1.0 is pure FlatIP and
alpha = 0.0 is pure BM25. Retrieval is deterministic, so one pass per alpha is exact.
Writes evaluation/results/review4_hybrid_alpha_sweep.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation import run_trustrag_opt_variability as opt
from evaluation.metrics import mrr

OUT = ROOT / "evaluation" / "results" / "review4_hybrid_alpha_sweep.json"
QUERY_VECS = ROOT / "evaluation" / "results" / "review4_query_embeddings.npy"
ALPHAS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# FAISS and PyTorch cannot share a process (OMP Error #15), so embed in a child process.
subprocess.run([sys.executable, str(ROOT / "evaluation" / "run_trustrag_opt_variability.py"),
                "--embed-queries", str(QUERY_VECS)], check=True)
query_vectors = np.load(QUERY_VECS)

vectors, chunks, dim, ntotal = opt.load_saved_vectors()
queries = json.loads(opt.TEST_SRC.read_text())
flat = opt.build_flat(vectors)
bm25 = opt.BM25Index([c["text"] for c in chunks])
K = opt.K

dense_all, exact_ids = [], []
for qv in query_vectors:
    scores, ids = flat.search(opt.as_query(qv), ntotal)
    dense = np.full(ntotal, -1e9)
    dense[ids[0]] = scores[0]
    dense_all.append(dense)
    exact_ids.append(ids[0][:K])
sparse_all = []
for q in queries:
    s = bm25.score(q["question"])
    sparse_all.append(s / s.max() if s.max() > 0 else s)

results = []
for alpha in ALPHAS:
    per_q = []
    for qi, q in enumerate(queries):
        fused = alpha * dense_all[qi] + (1 - alpha) * sparse_all[qi]
        top = np.argsort(-fused, kind="stable")[:K]
        ranked_src = [chunks[i]["source_file"] for i in top]
        rel = q["relevant_sources"]
        per_q.append({
            "agreement@5": opt.agreement(top, exact_ids[qi]),
            "recall@5": opt.gold_source_recall(top.tolist(), rel, chunks) if rel else None,
            "hit@5": float(bool(set(rel) & set(ranked_src))) if rel else None,
            "mrr@5": mrr(rel, ranked_src) if rel else None,
        })
    scored = [r for r in per_q if r["recall@5"] is not None]
    results.append({
        "alpha": alpha,
        "recall@5": round(float(np.mean([r["recall@5"] for r in scored])), 4),
        "hit@5": round(float(np.mean([r["hit@5"] for r in scored])), 4),
        "mrr@5": round(float(np.mean([r["mrr@5"] for r in scored])), 4),
        "agreement@5_vs_flatip": round(float(np.mean([r["agreement@5"] for r in per_q])), 4),
        "questions_scored": len(scored),
    })

OUT.write_text(json.dumps({"k": K, "chunks": ntotal, "questions": len(queries),
                           "fusion": "alpha*dense + (1-alpha)*bm25/max(bm25)", "results": results}, indent=2))
print(f"{ntotal} chunks, {len(queries)} questions ({results[0]['questions_scored']} with gold sources), K={K}")
print("| alpha | Recall@5 | Hit@5 | MRR@5 | Agreement@5 vs FlatIP |")
print("|---|---|---|---|---|")
for r in results:
    print(f"| {r['alpha']} | {r['recall@5']} | {r['hit@5']} | {r['mrr@5']} | {r['agreement@5_vs_flatip']} |")
