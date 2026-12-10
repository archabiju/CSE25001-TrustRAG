# RAGBench expertqa test, NLI fine-tuned on the train split — measured results

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5971 | 0.5093 | 0.5497 | 0.7659 | 0.7039 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5699 | 0.6667 | 0.6145 | 0.7635 | 0.6431 (0.79) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7036 | 0.6067 (0.8) |
| Cosine only | 0.5056 | 0.47 | 0.4871 | 0.6801 | 0.5969 (0.62) |
| NLI + BERTScore | 0.6044 | 0.5093 | 0.5528 | 0.7628 | 0.6446 (0.74) |
| TrustRAG (all three) | 0.5971 | 0.5093 | 0.5497 | 0.7659 | 0.6463 (0.76) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5207 | 0.5735 | 0.5458 | 0.7147 | 0.6136 (0.72) |
| 2-sentence windows (shipped) | 0.5971 | 0.5093 | 0.5497 | 0.7659 | 0.6463 (0.76) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 57.5 | 23.6 | 18.9 |
| Hallucinated claims | 16.4 | 32.7 | 50.9 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679