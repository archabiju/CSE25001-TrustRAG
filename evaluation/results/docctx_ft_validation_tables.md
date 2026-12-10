# RAGBench expertqa validation, own-document context, fine-tuned NLI

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6465 | 0.648 | 0.6473 | 0.7944 | 0.7466 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5882 | 0.7399 | 0.6554 | 0.7938 | 0.6616 (0.63) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7172 | 0.5878 (0.81) |
| Cosine only | 0.5289 | 0.4507 | 0.4867 | 0.6996 | 0.5898 (0.65) |
| NLI + BERTScore | 0.637 | 0.657 | 0.6468 | 0.7916 | 0.6628 (0.68) |
| TrustRAG (all three) | 0.6465 | 0.648 | 0.6473 | 0.7944 | 0.669 (0.76) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5532 | 0.6996 | 0.6178 | 0.7686 | 0.6298 (0.59) |
| 2-sentence windows (shipped) | 0.6465 | 0.648 | 0.6473 | 0.7944 | 0.669 (0.76) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 61.7 | 18.4 | 19.8 |
| Hallucinated claims | 15.7 | 19.5 | 64.8 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95