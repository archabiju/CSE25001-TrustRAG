# RAGBench emanual validation, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

131 questions / 878 labelled claims (56 hallucinated) · 109-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1546 | 0.5357 | 0.24 | 0.7681 | 0.7836 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1407 | 0.6786 | 0.2331 | 0.7578 | 0.2511 (0.1) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1641 (0.83) |
| Cosine only | 0.0887 | 0.3214 | 0.139 | 0.5716 | 0.1422 (0.46) |
| NLI + BERTScore | 0.1535 | 0.5893 | 0.2435 | 0.766 | 0.2553 (0.39) |
| TrustRAG (all three) | 0.1546 | 0.5357 | 0.24 | 0.7681 | 0.2455 (0.52) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1278 | 0.5179 | 0.2049 | 0.6641 | 0.2317 (0.41) |
| 2-sentence windows (shipped) | 0.1546 | 0.5357 | 0.24 | 0.7681 | 0.2455 (0.52) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 63.6 | 16.4 | 20.0 |
| Hallucinated claims | 21.4 | 25.0 | 53.6 |

## Retrieval (doc-level, k=5)

Recall@5 0.959 · MRR 0.8106 · NDCG@5 0.8417 · Hit@5 0.9846