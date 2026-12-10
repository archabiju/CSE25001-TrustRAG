# RAGBench expertqa validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

194 questions / 1243 labelled claims (446 hallucinated) · 922-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6518 | 0.5583 | 0.6014 | 0.7822 | 0.7345 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.6234 | 0.6457 | 0.6344 | 0.777 | 0.6572 (0.72) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7172 | 0.5878 (0.81) |
| Cosine only | 0.5289 | 0.4507 | 0.4867 | 0.6996 | 0.5898 (0.65) |
| NLI + BERTScore | 0.6443 | 0.5605 | 0.5995 | 0.7786 | 0.6601 (0.77) |
| TrustRAG (all three) | 0.6518 | 0.5583 | 0.6014 | 0.7822 | 0.6588 (0.72) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5704 | 0.6996 | 0.6284 | 0.7655 | 0.636 (0.49) |
| 2-sentence windows (shipped) | 0.6518 | 0.5583 | 0.6014 | 0.7822 | 0.6588 (0.72) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 66.2 | 17.1 | 16.7 |
| Hallucinated claims | 22.4 | 21.7 | 55.8 |

## Retrieval (doc-level, k=5)

Recall@5 0.8936 · MRR 0.8178 · NDCG@5 0.9197 · Hit@5 0.95