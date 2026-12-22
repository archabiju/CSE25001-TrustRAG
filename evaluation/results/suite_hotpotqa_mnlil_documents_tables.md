# RAGBench hotpotqa test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

389 questions / 441 labelled claims (33 hallucinated) · 1548-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1106 | 0.697 | 0.1909 | 0.6911 | 0.5578 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1097 | 0.7879 | 0.1926 | 0.6656 | 0.2008 (0.31) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.5521 | 0.16 (0.83) |
| Cosine only | 0.1081 | 0.1212 | 0.1143 | 0.5738 | 0.1712 (0.73) |
| NLI + BERTScore | 0.1101 | 0.7273 | 0.1912 | 0.6747 | 0.2025 (0.37) |
| TrustRAG (all three) | 0.1106 | 0.697 | 0.1909 | 0.6911 | 0.2276 (0.43) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1048 | 0.7273 | 0.1832 | 0.6768 | 0.2184 (0.43) |
| 2-sentence windows (shipped) | 0.1106 | 0.697 | 0.1909 | 0.6911 | 0.2276 (0.43) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 40.9 | 13.7 | 45.3 |
| Hallucinated claims | 15.2 | 15.2 | 69.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.8402 · MRR 0.9288 · NDCG@5 0.8184 · Hit@5 0.9794