# RAGBench msmarco test, shipped pipeline (retrieved context, base NLI)

422 questions / 1065 labelled claims (72 hallucinated) · 3474-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1062 | 0.5972 | 0.1803 | 0.6405 | 0.6329 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0964 | 0.6389 | 0.1676 | 0.6445 | 0.1849 (0.05) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6178 | 0.1727 (0.81) |
| Cosine only | 0.0855 | 0.1389 | 0.1058 | 0.5241 | 0.1327 (0.86) |
| NLI + BERTScore | 0.1034 | 0.6389 | 0.1779 | 0.6552 | 0.1883 (0.4) |
| TrustRAG (all three) | 0.1062 | 0.5972 | 0.1803 | 0.6405 | 0.1842 (0.49) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0794 | 0.7222 | 0.1431 | 0.5869 | 0.1673 (0.41) |
| 2-sentence windows (shipped) | 0.1062 | 0.5972 | 0.1803 | 0.6405 | 0.1842 (0.49) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 55.5 | 8.1 | 36.5 |
| Hallucinated claims | 34.7 | 5.6 | 59.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.712 · MRR 0.8953 · NDCG@5 0.8196 · Hit@5 0.9905