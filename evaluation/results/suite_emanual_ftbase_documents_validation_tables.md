# RAGBench emanual validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

131 questions / 878 labelled claims (56 hallucinated) · 109-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.3684 | 0.25 | 0.2979 | 0.7413 | 0.9248 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.3091 | 0.3036 | 0.3063 | 0.8022 | 0.3248 (0.61) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1641 (0.83) |
| Cosine only | 0.0887 | 0.3214 | 0.139 | 0.5716 | 0.1422 (0.46) |
| NLI + BERTScore | 0.3488 | 0.2679 | 0.303 | 0.7746 | 0.3065 (0.71) |
| TrustRAG (all three) | 0.3684 | 0.25 | 0.2979 | 0.7413 | 0.3 (0.63) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1707 | 0.5 | 0.2545 | 0.7369 | 0.2759 (0.47) |
| 2-sentence windows (shipped) | 0.3684 | 0.25 | 0.2979 | 0.7413 | 0.3 (0.63) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 88.7 | 8.4 | 2.9 |
| Hallucinated claims | 60.7 | 14.3 | 25.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.959 · MRR 0.8106 · NDCG@5 0.8417 · Hit@5 0.9846