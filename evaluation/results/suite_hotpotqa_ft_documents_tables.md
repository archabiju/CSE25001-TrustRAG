# RAGBench hotpotqa test, fine-tuned NLI (6 configs), own-document context

389 questions / 441 labelled claims (33 hallucinated) · 1548-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 1.0 | 0.0303 | 0.0588 | 0.6404 | 0.9274 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5 | 0.0303 | 0.0571 | 0.6594 | 0.2703 (0.92) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5521 | 0.16 (0.83) |
| Cosine only | 0.1081 | 0.1212 | 0.1143 | 0.5738 | 0.1712 (0.73) |
| NLI + BERTScore | 1.0 | 0.0303 | 0.0588 | 0.6387 | 0.2353 (0.82) |
| TrustRAG (all three) | 1.0 | 0.0303 | 0.0588 | 0.6404 | 0.1987 (0.83) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0 | 0.0 | 0.0 | 0.6433 | 0.1935 (0.8) |
| 2-sentence windows (shipped) | 1.0 | 0.0303 | 0.0588 | 0.6404 | 0.1987 (0.83) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 95.6 | 4.4 | 0.0 |
| Hallucinated claims | 90.9 | 6.1 | 3.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8402 · MRR 0.9288 · NDCG@5 0.8184 · Hit@5 0.9794