# RAGBench msmarco test, DeBERTa-v3-large MNLI/FEVER/ANLI (zero-shot), own-document context

422 questions / 1065 labelled claims (72 hallucinated) · 3474-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.1326 | 0.4861 | 0.2083 | 0.6681 | 0.7502 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.1274 | 0.6389 | 0.2125 | 0.6871 | 0.2173 (0.32) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6025 | 0.1686 (0.81) |
| Cosine only | 0.0673 | 0.0972 | 0.0795 | 0.4991 | 0.1298 (0.93) |
| NLI + BERTScore | 0.1242 | 0.5417 | 0.2021 | 0.6868 | 0.2152 (0.57) |
| TrustRAG (all three) | 0.1326 | 0.4861 | 0.2083 | 0.6681 | 0.2139 (0.59) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.1155 | 0.5278 | 0.1895 | 0.6223 | 0.1912 (0.51) |
| 2-sentence windows (shipped) | 0.1326 | 0.4861 | 0.2083 | 0.6681 | 0.2139 (0.59) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 64.6 | 12.4 | 23.1 |
| Hallucinated claims | 36.1 | 15.3 | 48.6 |

## Retrieval (doc-level, k=5)

Recall@5 0.712 · MRR 0.8953 · NDCG@5 0.8196 · Hit@5 0.9905