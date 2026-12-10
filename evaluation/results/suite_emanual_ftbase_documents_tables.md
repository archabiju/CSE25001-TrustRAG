# RAGBench emanual test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

132 questions / 857 labelled claims (38 hallucinated) · 106-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1538 | 0.1053 | 0.125 | 0.632 | 0.9347 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1707 | 0.1842 | 0.1772 | 0.7287 | 0.2462 (0.86) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1556 (0.81) |
| Cosine only | 0.0324 | 0.1579 | 0.0538 | 0.438 | 0.0855 (0.89) |
| NLI + BERTScore | 0.2 | 0.1579 | 0.1765 | 0.7039 | 0.2299 (0.72) |
| TrustRAG (all three) | 0.1538 | 0.1053 | 0.125 | 0.632 | 0.2063 (0.75) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0775 | 0.2632 | 0.1198 | 0.5246 | 0.1391 (0.43) |
| 2-sentence windows (shipped) | 0.1538 | 0.1053 | 0.125 | 0.632 | 0.2063 (0.75) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 90.8 | 6.5 | 2.7 |
| Hallucinated claims | 65.8 | 23.7 | 10.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.8649 · MRR 0.7234 · NDCG@5 0.7353 · Hit@5 0.9318