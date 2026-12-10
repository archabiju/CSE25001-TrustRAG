# RAGBench techqa test, shipped pipeline (retrieved context, base NLI)

311 questions / 2783 labelled claims (902 hallucinated) · 1068-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.3909 | 0.8359 | 0.5327 | 0.6517 | 0.5246 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.3827 | 0.8736 | 0.5323 | 0.6303 | 0.5335 (0.46) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5946 | 0.5423 (0.82) |
| Cosine only | 0.3781 | 0.5676 | 0.4539 | 0.5647 | 0.509 (0.67) |
| NLI + BERTScore | 0.3885 | 0.8348 | 0.5303 | 0.6489 | 0.5364 (0.38) |
| TrustRAG (all three) | 0.3909 | 0.8359 | 0.5327 | 0.6517 | 0.5404 (0.44) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.351 | 0.8681 | 0.4998 | 0.5863 | 0.5044 (0.64) |
| 2-sentence windows (shipped) | 0.3909 | 0.8359 | 0.5327 | 0.6517 | 0.5404 (0.44) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 24.3 | 13.2 | 62.5 |
| Hallucinated claims | 8.6 | 7.8 | 83.6 |

## Retrieval (doc-level, k=5)

Recall@5 0.6645 · MRR 0.6005 · NDCG@5 0.6224 · Hit@5 0.7229