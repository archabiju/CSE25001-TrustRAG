# val small

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4396 | 0.8812 | 0.5866 | 0.7347 | 0.5543 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4307 | 0.9193 | 0.5866 | 0.6741 | 0.5935 (0.05) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.706 | 0.5885 (0.82) |
| Cosine only | 0.4975 | 0.4439 | 0.4692 | 0.681 | 0.5916 (0.65) |
| NLI + BERTScore | 0.4322 | 0.8789 | 0.5795 | 0.7309 | 0.6183 (0.36) |
| TrustRAG (all three) | 0.4396 | 0.8812 | 0.5866 | 0.7347 | 0.6341 (0.41) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3848 | 0.9619 | 0.5496 | 0.6877 | 0.5956 (0.39) |
| 2-sentence windows (shipped) | 0.4396 | 0.8812 | 0.5866 | 0.7347 | 0.6341 (0.41) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 28.9 | 8.3 | 62.9 |
| Hallucinated claims | 5.4 | 6.5 | 88.1 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95