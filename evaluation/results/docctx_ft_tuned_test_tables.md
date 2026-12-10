# RAGBench expertqa test, own-document context, fine-tuned NLI, fusion tuned on validation

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.35, 0.45, 0.2) · thresholds 0.95/0.74

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5432 | 0.8199 | 0.6535 | 0.7804 | 0.6914 |

## Ablation

| Config | P | R | F1 @0.74 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5465 | 0.7909 | 0.6464 | 0.7801 | 0.6504 (0.67) |
| BERTScore only | 0.6231 | 0.1677 | 0.2643 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.4012 | 0.9627 | 0.5664 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.5599 | 0.7743 | 0.6499 | 0.7768 | 0.6506 (0.83) |
| TrustRAG (all three) | 0.5432 | 0.8199 | 0.6535 | 0.7804 | 0.6535 (0.74) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.74 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.484 | 0.8778 | 0.624 | 0.7502 | 0.624 (0.74) |
| 2-sentence windows (shipped) | 0.5432 | 0.8199 | 0.6535 | 0.7804 | 0.6535 (0.74) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 0.1 | 62.0 | 37.9 |
| Hallucinated claims | 0.0 | 18.0 | 82.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679