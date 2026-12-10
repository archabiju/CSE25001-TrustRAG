# RAGBench covidqa test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

246 questions / 390 labelled claims (43 hallucinated) · 902-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1667 | 0.0465 | 0.0727 | 0.6225 | 0.8692 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.2727 | 0.1395 | 0.1846 | 0.6981 | 0.2857 (0.9) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6211 | 0.2446 (0.82) |
| Cosine only | 0.0877 | 0.1163 | 0.1 | 0.4939 | 0.1991 (0.95) |
| NLI + BERTScore | 0.1538 | 0.0465 | 0.0714 | 0.6821 | 0.2949 (0.91) |
| TrustRAG (all three) | 0.1667 | 0.0465 | 0.0727 | 0.6225 | 0.2727 (0.8) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0938 | 0.0698 | 0.08 | 0.6016 | 0.2411 (0.86) |
| 2-sentence windows (shipped) | 0.1667 | 0.0465 | 0.0727 | 0.6225 | 0.2727 (0.8) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 89.9 | 7.2 | 2.9 |
| Hallucinated claims | 76.7 | 18.6 | 4.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.6794 · MRR 0.6835 · NDCG@5 0.6157 · Hit@5 0.8636