# RAGBench expertqa test, own-document context, base NLI

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4609 | 0.8551 | 0.599 | 0.7558 | 0.5937 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4414 | 0.8737 | 0.5865 | 0.707 | 0.6009 (0.1) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.5271 | 0.4638 | 0.4934 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.4551 | 0.8613 | 0.5956 | 0.7391 | 0.622 (0.36) |
| TrustRAG (all three) | 0.4609 | 0.8551 | 0.599 | 0.7558 | 0.6367 (0.42) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3913 | 0.9462 | 0.5536 | 0.723 | 0.6071 (0.4) |
| 2-sentence windows (shipped) | 0.4609 | 0.8551 | 0.599 | 0.7558 | 0.6367 (0.42) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 33.1 | 11.8 | 55.0 |
| Hallucinated claims | 9.5 | 5.0 | 85.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679