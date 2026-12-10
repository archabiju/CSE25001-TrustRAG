# RAGBench techqa validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

303 questions / 2958 labelled claims (901 hallucinated) · 1049-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5218 | 0.5838 | 0.5511 | 0.739 | 0.7103 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5145 | 0.6693 | 0.5818 | 0.758 | 0.5991 (0.84) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6045 | 0.5153 (0.82) |
| Cosine only | 0.3513 | 0.5794 | 0.4374 | 0.5498 | 0.4792 (0.61) |
| NLI + BERTScore | 0.5216 | 0.5771 | 0.5479 | 0.7492 | 0.5902 (0.81) |
| TrustRAG (all three) | 0.5218 | 0.5838 | 0.5511 | 0.739 | 0.5831 (0.74) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3987 | 0.8124 | 0.5349 | 0.6513 | 0.5365 (0.49) |
| 2-sentence windows (shipped) | 0.5218 | 0.5838 | 0.5511 | 0.739 | 0.5831 (0.74) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 55.1 | 21.5 | 23.4 |
| Hallucinated claims | 17.8 | 23.9 | 58.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.6877 · MRR 0.6211 · NDCG@5 0.6659 · Hit@5 0.7343