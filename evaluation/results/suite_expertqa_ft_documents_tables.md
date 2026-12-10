# RAGBench expertqa test, fine-tuned NLI (6 configs), own-document context

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5947 | 0.5072 | 0.5475 | 0.7569 | 0.7024 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5562 | 0.6149 | 0.5841 | 0.7512 | 0.6271 (0.87) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.5271 | 0.4638 | 0.4934 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.5843 | 0.5093 | 0.5442 | 0.7529 | 0.6303 (0.84) |
| TrustRAG (all three) | 0.5947 | 0.5072 | 0.5475 | 0.7569 | 0.6384 (0.77) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5124 | 0.6832 | 0.5856 | 0.7303 | 0.6057 (0.74) |
| 2-sentence windows (shipped) | 0.5947 | 0.5072 | 0.5475 | 0.7569 | 0.6384 (0.77) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 61.3 | 19.7 | 19.0 |
| Hallucinated claims | 21.1 | 28.2 | 50.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679