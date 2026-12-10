# RAGBench hotpotqa test, shipped pipeline (retrieved context, base NLI)

389 questions / 441 labelled claims (33 hallucinated) · 1548-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0789 | 0.7273 | 0.1424 | 0.5327 | 0.3447 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0805 | 0.7879 | 0.1461 | 0.4834 | 0.1512 (0.24) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5245 | 0.1548 (0.83) |
| Cosine only | 0.0833 | 0.1212 | 0.0988 | 0.5515 | 0.1661 (0.73) |
| NLI + BERTScore | 0.0801 | 0.7576 | 0.1449 | 0.522 | 0.1499 (0.51) |
| TrustRAG (all three) | 0.0789 | 0.7273 | 0.1424 | 0.5327 | 0.1532 (0.44) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.08 | 0.7879 | 0.1453 | 0.5403 | 0.1626 (0.43) |
| 2-sentence windows (shipped) | 0.0789 | 0.7273 | 0.1424 | 0.5327 | 0.1532 (0.44) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 25.0 | 6.4 | 68.6 |
| Hallucinated claims | 21.2 | 6.1 | 72.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.8402 · MRR 0.9288 · NDCG@5 0.8184 · Hit@5 0.9794