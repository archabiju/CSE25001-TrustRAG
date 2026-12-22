# RAGBench expertqa validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5328 | 0.6928 | 0.6023 | 0.7408 | 0.6718 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4893 | 0.7691 | 0.5981 | 0.704 | 0.6051 (0.79) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7172 | 0.5878 (0.81) |
| Cosine only | 0.5289 | 0.4507 | 0.4867 | 0.6996 | 0.5898 (0.65) |
| NLI + BERTScore | 0.5162 | 0.6771 | 0.5858 | 0.7238 | 0.6067 (0.79) |
| TrustRAG (all three) | 0.5328 | 0.6928 | 0.6023 | 0.7408 | 0.6134 (0.56) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.533 | 0.4709 | 0.5 | 0.7167 | 0.6004 (0.6) |
| 2-sentence windows (shipped) | 0.5328 | 0.6928 | 0.6023 | 0.7408 | 0.6134 (0.56) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 46.2 | 19.8 | 34.0 |
| Hallucinated claims | 14.6 | 16.1 | 69.3 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95