# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.7451 | 0.9744 | 0.8444 | 0.8817 | 0.8716 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.7451 | 0.9744 | 0.8444 | 0.9511 | 0.8444 (0.08) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7509 | 0.6444 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.5744 | 0.5417 (0.75) |
| NLI + BERTScore | 0.7451 | 0.9744 | 0.8444 | 0.8659 | 0.8444 (0.42) |
| TrustRAG (all three) | 0.7451 | 0.9744 | 0.8444 | 0.8817 | 0.8444 (0.46) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.825 | 0.8462 | 0.8354 | 0.9308 | 0.8444 (0.65) |
| 2-sentence windows (shipped) | 0.7451 | 0.9744 | 0.8444 | 0.8817 | 0.8444 (0.46) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 81.4 | 0.0 | 18.6 |
| Hallucinated claims | 2.6 | 0.0 | 97.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.7973 · MRR 0.7905 · NDCG@5 0.7669 · Hit@5 0.8378