# RAGBench expertqa validation, fine-tuned NLI (6 configs), own-document context

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6398 | 0.5695 | 0.6026 | 0.7731 | 0.7305 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.582 | 0.6525 | 0.6152 | 0.766 | 0.6465 (0.76) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7172 | 0.5878 (0.81) |
| Cosine only | 0.5289 | 0.4507 | 0.4867 | 0.6996 | 0.5898 (0.65) |
| NLI + BERTScore | 0.6182 | 0.5628 | 0.5892 | 0.7693 | 0.6495 (0.77) |
| TrustRAG (all three) | 0.6398 | 0.5695 | 0.6026 | 0.7731 | 0.6525 (0.73) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5338 | 0.7085 | 0.6089 | 0.7463 | 0.6166 (0.64) |
| 2-sentence windows (shipped) | 0.6398 | 0.5695 | 0.6026 | 0.7731 | 0.6525 (0.73) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 60.5 | 21.6 | 17.9 |
| Hallucinated claims | 18.2 | 24.9 | 57.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95