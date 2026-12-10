# RAGBench expertqa (full test split), fusion tuned on the validation split — measured results

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.1, 0.6, 0.3) · thresholds 0.92/0.67

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5305 | 0.7557 | 0.6234 | 0.7374 | 0.676 |

## Ablation

| Config | P | R | F1 @0.67 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.4293 | 0.9048 | 0.5823 | 0.6939 | 0.5959 (0.11) |
| BERTScore only | 0.75 | 0.0062 | 0.0123 | 0.7036 | 0.6067 (0.8) |
| Cosine only | 0.4446 | 0.8799 | 0.5907 | 0.6801 | 0.5969 (0.62) |
| NLI + BERTScore | 0.5423 | 0.5176 | 0.5297 | 0.7283 | 0.6218 (0.7) |
| TrustRAG (all three) | 0.5305 | 0.7557 | 0.6234 | 0.7374 | 0.6412 (0.69) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.67 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.4561 | 0.9151 | 0.6088 | 0.7042 | 0.6133 (0.66) |
| 2-sentence windows (shipped) | 0.5305 | 0.7557 | 0.6234 | 0.7374 | 0.6412 (0.69) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 0.1 | 63.1 | 36.8 |
| Hallucinated claims | 0.0 | 24.4 | 75.6 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679