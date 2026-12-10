# RAGBench expertqa test, shipped pipeline (retrieved context, base NLI)

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.454 | 0.8675 | 0.596 | 0.7342 | 0.5827 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.439 | 0.8861 | 0.5871 | 0.6939 | 0.5959 (0.11) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7036 | 0.6067 (0.8) |
| Cosine only | 0.5056 | 0.47 | 0.4871 | 0.6801 | 0.5969 (0.62) |
| NLI + BERTScore | 0.4468 | 0.8696 | 0.5903 | 0.7217 | 0.6155 (0.36) |
| TrustRAG (all three) | 0.454 | 0.8675 | 0.596 | 0.7342 | 0.6295 (0.42) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3871 | 0.9441 | 0.5491 | 0.6966 | 0.6026 (0.4) |
| 2-sentence windows (shipped) | 0.454 | 0.8675 | 0.596 | 0.7342 | 0.6295 (0.42) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 31.8 | 10.8 | 57.4 |
| Hallucinated claims | 8.7 | 4.6 | 86.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679