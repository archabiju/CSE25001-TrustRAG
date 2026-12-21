# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.8605 | 0.9487 | 0.9024 | 0.9247 | 0.9266 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.8605 | 0.9487 | 0.9024 | 0.9822 | 0.9157 (0.9) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7967 | 0.6667 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.5744 | 0.5417 (0.75) |
| NLI + BERTScore | 0.8605 | 0.9487 | 0.9024 | 0.9267 | 0.9157 (0.85) |
| TrustRAG (all three) | 0.8605 | 0.9487 | 0.9024 | 0.9247 | 0.9024 (0.46) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.825 | 0.8462 | 0.8354 | 0.9308 | 0.8444 (0.65) |
| 2-sentence windows (shipped) | 0.8605 | 0.9487 | 0.9024 | 0.9247 | 0.9024 (0.46) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 91.4 | 0.0 | 8.6 |
| Hallucinated claims | 5.1 | 0.0 | 94.9 |

## Retrieval (doc-level, k=5)

Recall@5 0.7973 · MRR 0.7905 · NDCG@5 0.7669 · Hit@5 0.8378