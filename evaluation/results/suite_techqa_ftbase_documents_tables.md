# RAGBench techqa test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

311 questions / 2783 labelled claims (902 hallucinated) · 1068-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5658 | 0.6818 | 0.6184 | 0.7644 | 0.7273 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5414 | 0.7328 | 0.6227 | 0.7726 | 0.63 (0.71) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.623 | 0.5542 (0.82) |
| Cosine only | 0.3896 | 0.5987 | 0.472 | 0.5909 | 0.5214 (0.66) |
| NLI + BERTScore | 0.57 | 0.6818 | 0.6209 | 0.7649 | 0.6287 (0.72) |
| TrustRAG (all three) | 0.5658 | 0.6818 | 0.6184 | 0.7644 | 0.6262 (0.51) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.4393 | 0.8426 | 0.5775 | 0.6947 | 0.5799 (0.47) |
| 2-sentence windows (shipped) | 0.5658 | 0.6818 | 0.6184 | 0.7644 | 0.6262 (0.51) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 53.6 | 21.3 | 25.1 |
| Hallucinated claims | 14.4 | 17.4 | 68.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.6645 · MRR 0.6005 · NDCG@5 0.6224 · Hit@5 0.7229