# RAGBench techqa validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

303 questions / 2958 labelled claims (901 hallucinated) · 1049-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4202 | 0.6837 | 0.5205 | 0.6804 | 0.6163 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4091 | 0.7669 | 0.5336 | 0.6831 | 0.5372 (0.57) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6045 | 0.5153 (0.82) |
| Cosine only | 0.3513 | 0.5794 | 0.4374 | 0.5498 | 0.4792 (0.61) |
| NLI + BERTScore | 0.4176 | 0.6781 | 0.5169 | 0.6854 | 0.5386 (0.6) |
| TrustRAG (all three) | 0.4202 | 0.6837 | 0.5205 | 0.6804 | 0.5385 (0.64) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3846 | 0.5194 | 0.4419 | 0.6257 | 0.5091 (0.69) |
| 2-sentence windows (shipped) | 0.4202 | 0.6837 | 0.5205 | 0.6804 | 0.5385 (0.64) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 41.2 | 17.5 | 41.3 |
| Hallucinated claims | 15.3 | 16.3 | 68.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.6877 · MRR 0.6211 · NDCG@5 0.6659 · Hit@5 0.7343