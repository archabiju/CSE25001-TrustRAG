# RAGBench emanual validation, fine-tuned NLI (6 configs), own-document context

131 questions / 878 labelled claims (56 hallucinated) · 109-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.3333 | 0.375 | 0.3529 | 0.77 | 0.9123 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.2791 | 0.4286 | 0.338 | 0.8048 | 0.3636 (0.39) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1641 (0.83) |
| Cosine only | 0.0887 | 0.3214 | 0.139 | 0.5716 | 0.1422 (0.46) |
| NLI + BERTScore | 0.3182 | 0.375 | 0.3443 | 0.7926 | 0.3529 (0.48) |
| TrustRAG (all three) | 0.3333 | 0.375 | 0.3529 | 0.77 | 0.3738 (0.47) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1579 | 0.5893 | 0.2491 | 0.7611 | 0.2917 (0.43) |
| 2-sentence windows (shipped) | 0.3333 | 0.375 | 0.3529 | 0.77 | 0.3738 (0.47) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 85.0 | 9.9 | 5.1 |
| Hallucinated claims | 50.0 | 12.5 | 37.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.959 · MRR 0.8106 · NDCG@5 0.8417 · Hit@5 0.9846