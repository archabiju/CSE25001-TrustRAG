# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 1.0 | 0.9744 | 0.987 | 0.9806 | 0.9908 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.9744 | 0.9744 | 0.9744 | 0.9996 | 0.987 (0.08) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.8467 | 0.7042 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.574 | 0.5417 (0.75) |
| NLI + BERTScore | 1.0 | 0.9744 | 0.987 | 0.9978 | 0.987 (0.42) |
| TrustRAG (all three) | 1.0 | 0.9744 | 0.987 | 0.9806 | 0.987 (0.46) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.8462 | 0.8462 | 0.8462 | 0.9388 | 0.8539 (0.66) |
| 2-sentence windows (shipped) | 1.0 | 0.9744 | 0.987 | 0.9806 | 0.987 (0.46) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 98.6 | 1.4 | 0.0 |
| Hallucinated claims | 2.6 | 0.0 | 97.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.9595 · MRR 0.9363 · NDCG@5 0.9293 · Hit@5 0.973