# RAGBench emanual test, fine-tuned NLI (6 configs), own-document context

132 questions / 857 labelled claims (38 hallucinated) · 106-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0741 | 0.0526 | 0.0615 | 0.6278 | 0.9288 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1132 | 0.1579 | 0.1319 | 0.6981 | 0.1951 (0.71) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6449 | 0.1556 (0.81) |
| Cosine only | 0.0324 | 0.1579 | 0.0538 | 0.438 | 0.0855 (0.89) |
| NLI + BERTScore | 0.1429 | 0.1053 | 0.1212 | 0.7001 | 0.186 (0.77) |
| TrustRAG (all three) | 0.0741 | 0.0526 | 0.0615 | 0.6278 | 0.1648 (0.78) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0656 | 0.3158 | 0.1086 | 0.5407 | 0.1385 (0.42) |
| 2-sentence windows (shipped) | 0.0741 | 0.0526 | 0.0615 | 0.6278 | 0.1648 (0.78) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 87.3 | 9.6 | 3.1 |
| Hallucinated claims | 71.1 | 23.7 | 5.3 |

## Retrieval (doc-level, k=5)

Recall@5 0.8649 · MRR 0.7234 · NDCG@5 0.7353 · Hit@5 0.9318