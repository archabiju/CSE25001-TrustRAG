# RAGBench msmarco test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

422 questions / 1065 labelled claims (72 hallucinated) · 3474-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1111 | 0.0417 | 0.0606 | 0.5822 | 0.9127 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0833 | 0.0417 | 0.0556 | 0.6507 | 0.1761 (0.95) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6025 | 0.1686 (0.81) |
| Cosine only | 0.0673 | 0.0972 | 0.0795 | 0.4991 | 0.1298 (0.93) |
| NLI + BERTScore | 0.1034 | 0.0417 | 0.0594 | 0.6323 | 0.1772 (0.89) |
| TrustRAG (all three) | 0.1111 | 0.0417 | 0.0606 | 0.5822 | 0.1524 (0.89) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0641 | 0.0694 | 0.0667 | 0.5641 | 0.1512 (0.78) |
| 2-sentence windows (shipped) | 0.1111 | 0.0417 | 0.0606 | 0.5822 | 0.1524 (0.89) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 94.2 | 3.4 | 2.4 |
| Hallucinated claims | 94.4 | 1.4 | 4.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.712 · MRR 0.8953 · NDCG@5 0.8196 · Hit@5 0.9905