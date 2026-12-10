# RAGBench msmarco test, fine-tuned NLI (6 configs), own-document context

422 questions / 1065 labelled claims (72 hallucinated) · 3474-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0909 | 0.0278 | 0.0426 | 0.5834 | 0.9155 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0889 | 0.0556 | 0.0684 | 0.6284 | 0.1759 (0.95) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6025 | 0.1686 (0.81) |
| Cosine only | 0.0673 | 0.0972 | 0.0795 | 0.4991 | 0.1298 (0.93) |
| NLI + BERTScore | 0.125 | 0.0556 | 0.0769 | 0.6305 | 0.1707 (0.9) |
| TrustRAG (all three) | 0.0909 | 0.0278 | 0.0426 | 0.5834 | 0.1558 (0.89) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0674 | 0.0833 | 0.0745 | 0.5527 | 0.1471 (0.88) |
| 2-sentence windows (shipped) | 0.0909 | 0.0278 | 0.0426 | 0.5834 | 0.1558 (0.89) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 91.9 | 6.0 | 2.0 |
| Hallucinated claims | 88.9 | 8.3 | 2.8 |

## Retrieval (doc-level, k=5)

Recall@5 0.712 · MRR 0.8953 · NDCG@5 0.8196 · Hit@5 0.9905