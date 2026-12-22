# RAGBench expertqa test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5408 | 0.6853 | 0.6046 | 0.7614 | 0.6819 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5198 | 0.7888 | 0.6266 | 0.7347 | 0.6272 (0.49) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.5271 | 0.4638 | 0.4934 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.5287 | 0.6874 | 0.5977 | 0.7484 | 0.6301 (0.6) |
| TrustRAG (all three) | 0.5408 | 0.6853 | 0.6046 | 0.7614 | 0.6375 (0.63) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5434 | 0.5052 | 0.5236 | 0.7304 | 0.615 (0.59) |
| 2-sentence windows (shipped) | 0.5408 | 0.6853 | 0.6046 | 0.7614 | 0.6375 (0.63) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 48.7 | 19.2 | 32.0 |
| Hallucinated claims | 14.7 | 16.8 | 68.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679