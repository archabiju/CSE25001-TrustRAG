# RAGBench hotpotqa validation, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

424 questions / 492 labelled claims (29 hallucinated) · 1689-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 0.5261 | 0.937 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.0 | 0.0 | 0.0 | 0.6567 | 0.1928 (0.94) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.4342 | 0.1169 (0.89) |
| Cosine only | 0.0 | 0.0 | 0.0 | 0.5349 | 0.1242 (0.73) |
| NLI + BERTScore | 0.0 | 0.0 | 0.0 | 0.5193 | 0.1226 (0.94) |
| TrustRAG (all three) | 0.0 | 0.0 | 0.0 | 0.5261 | 0.1229 (0.88) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0 | 0.0 | 0.0 | 0.5815 | 0.1405 (0.82) |
| 2-sentence windows (shipped) | 0.0 | 0.0 | 0.0 | 0.5261 | 0.1229 (0.88) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 95.7 | 3.9 | 0.4 |
| Hallucinated claims | 96.6 | 3.4 | 0.0 |

## Retrieval (doc-level, k=5)

Recall@5 0.8398 · MRR 0.9271 · NDCG@5 0.8161 · Hit@5 0.9811