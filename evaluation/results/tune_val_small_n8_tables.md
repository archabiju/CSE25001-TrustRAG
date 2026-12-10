# val small n8

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4431 | 0.8386 | 0.5798 | 0.7224 | 0.564 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4349 | 0.8834 | 0.5828 | 0.6705 | 0.5903 (0.76) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7091 | 0.592 (0.82) |
| Cosine only | 0.4975 | 0.4439 | 0.4692 | 0.681 | 0.5916 (0.65) |
| NLI + BERTScore | 0.4368 | 0.8363 | 0.5738 | 0.7166 | 0.5961 (0.38) |
| TrustRAG (all three) | 0.4431 | 0.8386 | 0.5798 | 0.7224 | 0.6112 (0.41) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3848 | 0.9619 | 0.5496 | 0.6877 | 0.5956 (0.39) |
| 2-sentence windows (shipped) | 0.4431 | 0.8386 | 0.5798 | 0.7224 | 0.6112 (0.41) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 32.5 | 8.5 | 59.0 |
| Hallucinated claims | 7.2 | 9.0 | 83.9 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95