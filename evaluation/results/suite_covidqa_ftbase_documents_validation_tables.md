# RAGBench covidqa validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

267 questions / 418 labelled claims (40 hallucinated) · 948-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1429 | 0.05 | 0.0741 | 0.6663 | 0.8804 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.15 | 0.075 | 0.1 | 0.7212 | 0.3145 (0.94) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6222 | 0.2575 (0.85) |
| Cosine only | 0.1154 | 0.15 | 0.1304 | 0.5481 | 0.197 (0.81) |
| NLI + BERTScore | 0.2 | 0.075 | 0.1091 | 0.7122 | 0.3097 (0.89) |
| TrustRAG (all three) | 0.1429 | 0.05 | 0.0741 | 0.6663 | 0.2632 (0.83) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1087 | 0.125 | 0.1163 | 0.6275 | 0.2449 (0.77) |
| 2-sentence windows (shipped) | 0.1429 | 0.05 | 0.0741 | 0.6663 | 0.2632 (0.83) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 91.3 | 5.6 | 3.2 |
| Hallucinated claims | 82.5 | 12.5 | 5.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.6695 · MRR 0.6814 · NDCG@5 0.6067 · Hit@5 0.8359