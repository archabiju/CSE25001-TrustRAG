# RAGBench hotpotqa test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

389 questions / 441 labelled claims (33 hallucinated) · 1548-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 0.6348 | 0.9206 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.3333 | 0.0303 | 0.0556 | 0.6665 | 0.2588 (0.93) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5521 | 0.16 (0.83) |
| Cosine only | 0.1081 | 0.1212 | 0.1143 | 0.5738 | 0.1712 (0.73) |
| NLI + BERTScore | 0.0 | 0.0 | 0.0 | 0.6547 | 0.2121 (0.89) |
| TrustRAG (all three) | 0.0 | 0.0 | 0.0 | 0.6348 | 0.1951 (0.79) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.2727 | 0.0909 | 0.1364 | 0.649 | 0.2535 (0.73) |
| 2-sentence windows (shipped) | 0.0 | 0.0 | 0.0 | 0.6348 | 0.1951 (0.79) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 96.6 | 2.9 | 0.5 |
| Hallucinated claims | 87.9 | 12.1 | 0.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8402 · MRR 0.9288 · NDCG@5 0.8184 · Hit@5 0.9794