# RAGBench techqa test, fine-tuned NLI (6 configs), own-document context

311 questions / 2783 labelled claims (902 hallucinated) · 1068-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5216 | 0.6818 | 0.5911 | 0.7523 | 0.6942 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5045 | 0.7461 | 0.602 | 0.7637 | 0.6118 (0.62) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.623 | 0.5542 (0.82) |
| Cosine only | 0.3896 | 0.5987 | 0.472 | 0.5909 | 0.5214 (0.66) |
| NLI + BERTScore | 0.5344 | 0.6796 | 0.5983 | 0.7559 | 0.6104 (0.66) |
| TrustRAG (all three) | 0.5216 | 0.6818 | 0.5911 | 0.7523 | 0.6081 (0.71) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.4126 | 0.9024 | 0.5663 | 0.6923 | 0.5857 (0.41) |
| 2-sentence windows (shipped) | 0.5216 | 0.6818 | 0.5911 | 0.7523 | 0.6081 (0.71) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 49.7 | 20.4 | 30.0 |
| Hallucinated claims | 12.6 | 19.2 | 68.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.6645 · MRR 0.6005 · NDCG@5 0.6224 · Hit@5 0.7229