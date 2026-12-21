# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6531 | 0.8205 | 0.7273 | 0.8559 | 0.7798 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.6604 | 0.8974 | 0.7609 | 0.9038 | 0.766 (0.59) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7509 | 0.6444 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.5744 | 0.5417 (0.75) |
| NLI + BERTScore | 0.6531 | 0.8205 | 0.7273 | 0.8447 | 0.766 (0.7) |
| TrustRAG (all three) | 0.6531 | 0.8205 | 0.7273 | 0.8559 | 0.7609 (0.53) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3936 | 0.9487 | 0.5564 | 0.6863 | 0.5913 (0.4) |
| 2-sentence windows (shipped) | 0.6531 | 0.8205 | 0.7273 | 0.8559 | 0.7609 (0.53) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 68.6 | 7.1 | 24.3 |
| Hallucinated claims | 5.1 | 12.8 | 82.1 |

## Retrieval (doc-level, k=5)

Recall@5 0.7973 · MRR 0.7905 · NDCG@5 0.7669 · Hit@5 0.8378