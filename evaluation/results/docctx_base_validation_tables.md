# RAGBench expertqa validation, own-document context, base NLI

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4441 | 0.8722 | 0.5885 | 0.7535 | 0.5623 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4326 | 0.8991 | 0.5841 | 0.6921 | 0.6021 (0.06) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7172 | 0.5878 (0.81) |
| Cosine only | 0.5289 | 0.4507 | 0.4867 | 0.6996 | 0.5898 (0.65) |
| NLI + BERTScore | 0.4379 | 0.87 | 0.5826 | 0.746 | 0.6327 (0.36) |
| TrustRAG (all three) | 0.4441 | 0.8722 | 0.5885 | 0.7535 | 0.6404 (0.41) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3852 | 0.9439 | 0.5471 | 0.7133 | 0.602 (0.39) |
| 2-sentence windows (shipped) | 0.4441 | 0.8722 | 0.5885 | 0.7535 | 0.6404 (0.41) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 30.2 | 8.7 | 61.1 |
| Hallucinated claims | 7.0 | 5.8 | 87.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95