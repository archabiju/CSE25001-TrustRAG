# RAGBench hotpotqa validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

424 questions / 492 labelled claims (29 hallucinated) · 1689-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0776 | 0.6207 | 0.1379 | 0.5818 | 0.5427 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0706 | 0.6552 | 0.1275 | 0.6113 | 0.1552 (0.06) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.4342 | 0.1169 (0.89) |
| Cosine only | 0.0 | 0.0 | 0.0 | 0.5349 | 0.1242 (0.73) |
| NLI + BERTScore | 0.076 | 0.6552 | 0.1362 | 0.5797 | 0.1413 (0.45) |
| TrustRAG (all three) | 0.0776 | 0.6207 | 0.1379 | 0.5818 | 0.1569 (0.46) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0728 | 0.6552 | 0.131 | 0.59 | 0.1557 (0.42) |
| 2-sentence windows (shipped) | 0.0776 | 0.6207 | 0.1379 | 0.5818 | 0.1569 (0.46) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 41.0 | 12.7 | 46.2 |
| Hallucinated claims | 34.5 | 3.4 | 62.1 |

## Retrieval (doc-level, k=5)

Recall@5 0.8398 · MRR 0.9271 · NDCG@5 0.8161 · Hit@5 0.9811