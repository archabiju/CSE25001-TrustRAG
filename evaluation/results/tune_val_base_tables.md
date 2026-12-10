# val base

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.423 | 0.9238 | 0.5803 | 0.7299 | 0.5205 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4199 | 0.935 | 0.5796 | 0.6763 | 0.5828 (0.36) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.706 | 0.5885 (0.82) |
| Cosine only | 0.4975 | 0.4439 | 0.4692 | 0.681 | 0.5916 (0.65) |
| NLI + BERTScore | 0.4219 | 0.926 | 0.5796 | 0.7203 | 0.6098 (0.36) |
| TrustRAG (all three) | 0.423 | 0.9238 | 0.5803 | 0.7299 | 0.6289 (0.41) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3805 | 0.9709 | 0.5467 | 0.7018 | 0.6058 (0.39) |
| 2-sentence windows (shipped) | 0.423 | 0.9238 | 0.5803 | 0.7299 | 0.6289 (0.41) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 25.7 | 3.8 | 70.5 |
| Hallucinated claims | 5.4 | 2.2 | 92.4 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95