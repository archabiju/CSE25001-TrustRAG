# RAGBench msmarco validation, fine-tuned NLI (6 configs), own-document context

396 questions / 1069 labelled claims (63 hallucinated) · 3254-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1429 | 0.0635 | 0.0879 | 0.6011 | 0.9224 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1455 | 0.127 | 0.1356 | 0.6823 | 0.1893 (0.82) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5863 | 0.1561 (0.81) |
| Cosine only | 0.0368 | 0.0794 | 0.0503 | 0.49 | 0.1182 (0.9) |
| NLI + BERTScore | 0.2059 | 0.1111 | 0.1443 | 0.6435 | 0.1829 (0.81) |
| TrustRAG (all three) | 0.1429 | 0.0635 | 0.0879 | 0.6011 | 0.1575 (0.7) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.086 | 0.127 | 0.1026 | 0.5727 | 0.1366 (0.59) |
| 2-sentence windows (shipped) | 0.1429 | 0.0635 | 0.0879 | 0.6011 | 0.1575 (0.7) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 92.5 | 5.1 | 2.4 |
| Hallucinated claims | 82.5 | 11.1 | 6.3 |

## Retrieval (doc-level, k=5)

Recall@5 0.7077 · MRR 0.9026 · NDCG@5 0.8188 · Hit@5 0.9848