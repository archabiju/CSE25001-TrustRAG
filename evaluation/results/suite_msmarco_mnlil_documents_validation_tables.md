# RAGBench msmarco validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

396 questions / 1069 labelled claims (63 hallucinated) · 3254-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1314 | 0.5714 | 0.2136 | 0.6883 | 0.7521 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1186 | 0.6667 | 0.2014 | 0.7162 | 0.2243 (0.06) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5863 | 0.1561 (0.81) |
| Cosine only | 0.0368 | 0.0794 | 0.0503 | 0.49 | 0.1182 (0.9) |
| NLI + BERTScore | 0.1226 | 0.619 | 0.2047 | 0.7091 | 0.2229 (0.41) |
| TrustRAG (all three) | 0.1314 | 0.5714 | 0.2136 | 0.6883 | 0.2139 (0.51) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1067 | 0.5556 | 0.179 | 0.6587 | 0.1985 (0.45) |
| 2-sentence windows (shipped) | 0.1314 | 0.5714 | 0.2136 | 0.6883 | 0.2139 (0.51) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 65.9 | 10.4 | 23.7 |
| Hallucinated claims | 33.3 | 9.5 | 57.1 |

## Retrieval (doc-level, k=5)

Recall@5 0.7077 · MRR 0.9026 · NDCG@5 0.8188 · Hit@5 0.9848