# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.8571 | 0.9231 | 0.8889 | 0.9161 | 0.9174 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.8571 | 0.9231 | 0.8889 | 0.9723 | 0.9024 (0.9) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7963 | 0.6667 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.5744 | 0.5417 (0.75) |
| NLI + BERTScore | 0.8537 | 0.8974 | 0.875 | 0.9223 | 0.9024 (0.85) |
| TrustRAG (all three) | 0.8571 | 0.9231 | 0.8889 | 0.9161 | 0.8889 (0.49) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.825 | 0.8462 | 0.8354 | 0.9308 | 0.8444 (0.65) |
| 2-sentence windows (shipped) | 0.8571 | 0.9231 | 0.8889 | 0.9161 | 0.8889 (0.49) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 91.4 | 0.0 | 8.6 |
| Hallucinated claims | 7.7 | 0.0 | 92.3 |

## Retrieval (doc-level, k=5)

Recall@5 0.7973 · MRR 0.7905 · NDCG@5 0.7669 · Hit@5 0.8378