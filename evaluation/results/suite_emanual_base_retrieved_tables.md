# RAGBench emanual test, shipped pipeline (retrieved context, base NLI)

132 questions / 857 labelled claims (38 hallucinated) · 106-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0627 | 0.6316 | 0.114 | 0.6421 | 0.5648 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0619 | 0.7368 | 0.1143 | 0.6528 | 0.122 (0.13) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.655 | 0.1544 (0.81) |
| Cosine only | 0.0316 | 0.1316 | 0.051 | 0.4528 | 0.0855 (0.89) |
| NLI + BERTScore | 0.0655 | 0.6842 | 0.1195 | 0.6755 | 0.1852 (0.36) |
| TrustRAG (all three) | 0.0627 | 0.6316 | 0.114 | 0.6421 | 0.1493 (0.42) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0426 | 0.7632 | 0.0807 | 0.5028 | 0.0878 (0.45) |
| 2-sentence windows (shipped) | 0.0627 | 0.6316 | 0.114 | 0.6421 | 0.1493 (0.42) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 43.2 | 12.9 | 43.8 |
| Hallucinated claims | 18.4 | 18.4 | 63.2 |

## Retrieval (doc-level, k=5)

Recall@5 0.8649 · MRR 0.7234 · NDCG@5 0.7353 · Hit@5 0.9318