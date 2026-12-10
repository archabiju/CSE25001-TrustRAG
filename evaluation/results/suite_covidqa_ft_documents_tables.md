# RAGBench covidqa test, fine-tuned NLI (6 configs), own-document context

246 questions / 390 labelled claims (43 hallucinated) · 902-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.2308 | 0.0698 | 0.1071 | 0.6292 | 0.8718 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.32 | 0.186 | 0.2353 | 0.6889 | 0.3008 (0.9) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6211 | 0.2446 (0.82) |
| Cosine only | 0.0877 | 0.1163 | 0.1 | 0.4939 | 0.1991 (0.95) |
| NLI + BERTScore | 0.25 | 0.0698 | 0.1091 | 0.6791 | 0.293 (0.88) |
| TrustRAG (all three) | 0.2308 | 0.0698 | 0.1071 | 0.6292 | 0.2655 (0.8) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1765 | 0.1395 | 0.1558 | 0.5795 | 0.2346 (0.81) |
| 2-sentence windows (shipped) | 0.2308 | 0.0698 | 0.1071 | 0.6292 | 0.2655 (0.8) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 89.0 | 8.1 | 2.9 |
| Hallucinated claims | 72.1 | 20.9 | 7.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.6794 · MRR 0.6835 · NDCG@5 0.6157 · Hit@5 0.8636