# RAGBench covidqa test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

246 questions / 390 labelled claims (43 hallucinated) · 902-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.21 | 0.4884 | 0.2937 | 0.7078 | 0.741 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.2077 | 0.6279 | 0.3121 | 0.7186 | 0.3254 (0.85) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6211 | 0.2446 (0.82) |
| Cosine only | 0.0877 | 0.1163 | 0.1 | 0.4939 | 0.1991 (0.95) |
| NLI + BERTScore | 0.2054 | 0.5349 | 0.2968 | 0.7269 | 0.3284 (0.81) |
| TrustRAG (all three) | 0.21 | 0.4884 | 0.2937 | 0.7078 | 0.3267 (0.77) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.2222 | 0.6047 | 0.325 | 0.7121 | 0.3436 (0.54) |
| 2-sentence windows (shipped) | 0.21 | 0.4884 | 0.2937 | 0.7078 | 0.3267 (0.77) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 65.4 | 11.8 | 22.8 |
| Hallucinated claims | 32.6 | 18.6 | 48.8 |

## Retrieval (doc-level, k=5)

Recall@5 0.6794 · MRR 0.6835 · NDCG@5 0.6157 · Hit@5 0.8636