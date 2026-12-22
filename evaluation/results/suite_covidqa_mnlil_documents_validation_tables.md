# RAGBench covidqa validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

267 questions / 418 labelled claims (40 hallucinated) · 948-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.2353 | 0.6 | 0.338 | 0.7554 | 0.7751 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1957 | 0.675 | 0.3034 | 0.7641 | 0.3566 (0.11) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6222 | 0.2575 (0.85) |
| Cosine only | 0.1154 | 0.15 | 0.1304 | 0.5481 | 0.197 (0.81) |
| NLI + BERTScore | 0.2273 | 0.625 | 0.3333 | 0.7537 | 0.3511 (0.43) |
| TrustRAG (all three) | 0.2353 | 0.6 | 0.338 | 0.7554 | 0.3538 (0.48) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.184 | 0.575 | 0.2788 | 0.7034 | 0.2979 (0.46) |
| 2-sentence windows (shipped) | 0.2353 | 0.6 | 0.338 | 0.7554 | 0.3538 (0.48) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 64.0 | 15.3 | 20.6 |
| Hallucinated claims | 27.5 | 12.5 | 60.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.6695 · MRR 0.6814 · NDCG@5 0.6067 · Hit@5 0.8359