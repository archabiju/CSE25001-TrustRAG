# RAGBench covidqa test, shipped pipeline (retrieved context, base NLI)

246 questions / 390 labelled claims (43 hallucinated) · 902-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1585 | 0.6744 | 0.2566 | 0.6173 | 0.5692 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1531 | 0.6977 | 0.251 | 0.6464 | 0.2672 (0.89) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6338 | 0.2632 (0.81) |
| Cosine only | 0.0972 | 0.1628 | 0.1217 | 0.5122 | 0.2041 (0.62) |
| NLI + BERTScore | 0.1551 | 0.6744 | 0.2522 | 0.6373 | 0.2606 (0.9) |
| TrustRAG (all three) | 0.1585 | 0.6744 | 0.2566 | 0.6173 | 0.2624 (0.48) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1333 | 0.7907 | 0.2282 | 0.5476 | 0.2345 (0.48) |
| 2-sentence windows (shipped) | 0.1585 | 0.6744 | 0.2566 | 0.6173 | 0.2624 (0.48) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 48.7 | 6.9 | 44.4 |
| Hallucinated claims | 27.9 | 4.7 | 67.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.6794 · MRR 0.6835 · NDCG@5 0.6157 · Hit@5 0.8636