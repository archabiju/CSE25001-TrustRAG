# RAGBench expertqa validation, NLI fine-tuned on the train split

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6087 | 0.6592 | 0.6329 | 0.7716 | 0.7257 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5633 | 0.7578 | 0.6463 | 0.7735 | 0.6556 (0.63) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.706 | 0.5885 (0.82) |
| Cosine only | 0.4975 | 0.4439 | 0.4692 | 0.681 | 0.5916 (0.65) |
| NLI + BERTScore | 0.6033 | 0.6614 | 0.631 | 0.7728 | 0.655 (0.7) |
| TrustRAG (all three) | 0.6087 | 0.6592 | 0.6329 | 0.7716 | 0.6592 (0.75) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5379 | 0.7152 | 0.6141 | 0.7483 | 0.6231 (0.64) |
| 2-sentence windows (shipped) | 0.6087 | 0.6592 | 0.6329 | 0.7716 | 0.6592 (0.75) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 58.2 | 18.1 | 23.7 |
| Hallucinated claims | 14.1 | 20.0 | 65.9 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95