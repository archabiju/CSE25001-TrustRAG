# RAGBench hotpotqa validation, fine-tuned NLI (6 configs), own-document context

424 questions / 492 labelled claims (29 hallucinated) · 1689-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 0.5121 | 0.939 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0 | 0.0 | 0.0 | 0.5907 | 0.1429 (0.93) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.4342 | 0.1169 (0.89) |
| Cosine only | 0.0 | 0.0 | 0.0 | 0.5349 | 0.1242 (0.73) |
| NLI + BERTScore | 0.0 | 0.0 | 0.0 | 0.4996 | 0.1172 (0.9) |
| TrustRAG (all three) | 0.0 | 0.0 | 0.0 | 0.5121 | 0.1223 (0.86) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0 | 0.0 | 0.0 | 0.5781 | 0.1389 (0.75) |
| 2-sentence windows (shipped) | 0.0 | 0.0 | 0.0 | 0.5121 | 0.1223 (0.86) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 97.2 | 2.6 | 0.2 |
| Hallucinated claims | 100.0 | 0.0 | 0.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8398 · MRR 0.9271 · NDCG@5 0.8161 · Hit@5 0.9811