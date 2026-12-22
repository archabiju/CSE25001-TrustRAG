# RAGBench emanual test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

132 questions / 857 labelled claims (38 hallucinated) · 106-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1278 | 0.6053 | 0.211 | 0.7457 | 0.7993 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1111 | 0.6842 | 0.1912 | 0.7794 | 0.234 (0.1) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1556 (0.81) |
| Cosine only | 0.0324 | 0.1579 | 0.0538 | 0.438 | 0.0855 (0.89) |
| NLI + BERTScore | 0.1283 | 0.6316 | 0.2133 | 0.7769 | 0.2459 (0.38) |
| TrustRAG (all three) | 0.1278 | 0.6053 | 0.211 | 0.7457 | 0.2222 (0.45) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.068 | 0.3684 | 0.1148 | 0.6129 | 0.1343 (0.57) |
| 2-sentence windows (shipped) | 0.1278 | 0.6053 | 0.211 | 0.7457 | 0.2222 (0.45) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 67.4 | 13.4 | 19.2 |
| Hallucinated claims | 23.7 | 15.8 | 60.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.8649 · MRR 0.7234 · NDCG@5 0.7353 · Hit@5 0.9318