# RAGBench expertqa validation, NLI fine-tuned on the train split — measured results

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6257 | 0.5022 | 0.5572 | 0.7676 | 0.7136 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5743 | 0.6502 | 0.6099 | 0.7628 | 0.6392 (0.76) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.706 | 0.5885 (0.82) |
| Cosine only | 0.4975 | 0.4439 | 0.4692 | 0.681 | 0.5916 (0.65) |
| NLI + BERTScore | 0.6098 | 0.5045 | 0.5521 | 0.7652 | 0.6396 (0.77) |
| TrustRAG (all three) | 0.6257 | 0.5022 | 0.5572 | 0.7676 | 0.6415 (0.76) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.566 | 0.6637 | 0.6109 | 0.7426 | 0.623 (0.55) |
| 2-sentence windows (shipped) | 0.6257 | 0.5022 | 0.5572 | 0.7676 | 0.6415 (0.76) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 55.3 | 27.9 | 16.8 |
| Hallucinated claims | 15.9 | 33.9 | 50.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95