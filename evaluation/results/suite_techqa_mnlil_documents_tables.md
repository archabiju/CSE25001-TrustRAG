# RAGBench techqa test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

311 questions / 2783 labelled claims (902 hallucinated) · 1068-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4657 | 0.7517 | 0.5751 | 0.7212 | 0.64 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4464 | 0.8259 | 0.5795 | 0.7102 | 0.5822 (0.59) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.623 | 0.5542 (0.82) |
| Cosine only | 0.3896 | 0.5987 | 0.472 | 0.5909 | 0.5214 (0.66) |
| NLI + BERTScore | 0.463 | 0.7428 | 0.5705 | 0.7203 | 0.5801 (0.72) |
| TrustRAG (all three) | 0.4657 | 0.7517 | 0.5751 | 0.7212 | 0.5821 (0.56) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.4405 | 0.5421 | 0.4861 | 0.6628 | 0.5513 (0.57) |
| 2-sentence windows (shipped) | 0.4657 | 0.7517 | 0.5751 | 0.7212 | 0.5821 (0.56) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 39.6 | 19.0 | 41.4 |
| Hallucinated claims | 10.8 | 14.1 | 75.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.6645 · MRR 0.6005 · NDCG@5 0.6224 · Hit@5 0.7229