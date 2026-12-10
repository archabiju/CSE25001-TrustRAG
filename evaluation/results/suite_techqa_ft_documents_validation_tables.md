# RAGBench techqa validation, fine-tuned NLI (6 configs), own-document context

303 questions / 2958 labelled claims (901 hallucinated) · 1049-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4737 | 0.5905 | 0.5257 | 0.7188 | 0.6755 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4747 | 0.6759 | 0.5577 | 0.7334 | 0.5834 (0.79) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6045 | 0.5153 (0.82) |
| Cosine only | 0.3513 | 0.5794 | 0.4374 | 0.5498 | 0.4792 (0.61) |
| NLI + BERTScore | 0.4805 | 0.5871 | 0.5285 | 0.7269 | 0.5813 (0.81) |
| TrustRAG (all three) | 0.4737 | 0.5905 | 0.5257 | 0.7188 | 0.5771 (0.72) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3939 | 0.8779 | 0.5438 | 0.6562 | 0.547 (0.48) |
| 2-sentence windows (shipped) | 0.4737 | 0.5905 | 0.5257 | 0.7188 | 0.5771 (0.72) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 51.3 | 19.9 | 28.7 |
| Hallucinated claims | 14.8 | 26.2 | 59.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.6877 · MRR 0.6211 · NDCG@5 0.6659 · Hit@5 0.7343