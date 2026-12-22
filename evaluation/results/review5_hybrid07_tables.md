# Review 2 — measured results

37 questions / 109 labelled claims (39 hallucinated) · 213-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.9062 | 0.7436 | 0.8169 | 0.9414 | 0.8807 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.9143 | 0.8205 | 0.8649 | 0.9626 | 0.875 (0.92) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.8471 | 0.7042 (0.81) |
| Cosine only | 0.3929 | 0.5641 | 0.4632 | 0.5758 | 0.5417 (0.75) |
| NLI + BERTScore | 0.9032 | 0.7179 | 0.8 | 0.9718 | 0.881 (0.9) |
| TrustRAG (all three) | 0.9062 | 0.7436 | 0.8169 | 0.9414 | 0.8718 (0.75) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3936 | 0.9487 | 0.5564 | 0.696 | 0.5913 (0.4) |
| 2-sentence windows (shipped) | 0.9062 | 0.7436 | 0.8169 | 0.9414 | 0.8718 (0.75) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 92.9 | 2.9 | 4.3 |
| Hallucinated claims | 12.8 | 12.8 | 74.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.9865 · MRR 0.9347 · NDCG@5 0.9374 · Hit@5 1.0