# RAGBench msmarco validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

396 questions / 1069 labelled claims (63 hallucinated) · 3254-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.16 | 0.0635 | 0.0909 | 0.6356 | 0.9252 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1556 | 0.1111 | 0.1296 | 0.7243 | 0.2542 (0.91) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5863 | 0.1561 (0.81) |
| Cosine only | 0.0368 | 0.0794 | 0.0503 | 0.49 | 0.1182 (0.9) |
| NLI + BERTScore | 0.1562 | 0.0794 | 0.1053 | 0.6884 | 0.2234 (0.85) |
| TrustRAG (all three) | 0.16 | 0.0635 | 0.0909 | 0.6356 | 0.186 (0.72) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0556 | 0.0794 | 0.0654 | 0.6123 | 0.1661 (0.76) |
| 2-sentence windows (shipped) | 0.16 | 0.0635 | 0.0909 | 0.6356 | 0.186 (0.72) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 92.4 | 5.5 | 2.1 |
| Hallucinated claims | 79.4 | 14.3 | 6.3 |

## Retrieval (doc-level, k=5)

Recall@5 0.7077 · MRR 0.9026 · NDCG@5 0.8188 · Hit@5 0.9848