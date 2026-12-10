# RAGBench expertqa (test, 100-example sample) — measured results

100 questions / 700 labelled claims (235 hallucinated) · 600-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.4397 | 0.8383 | 0.5769 | 0.7403 | 0.5871 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.425 | 0.8681 | 0.5706 | 0.6922 | 0.5788 (0.1) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7094 | 0.5946 (0.8) |
| Cosine only | 0.54 | 0.4596 | 0.4966 | 0.7162 | 0.599 (0.62) |
| NLI + BERTScore | 0.4295 | 0.8426 | 0.569 | 0.712 | 0.6036 (0.36) |
| TrustRAG (all three) | 0.4397 | 0.8383 | 0.5769 | 0.7403 | 0.6157 (0.42) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.3642 | 0.9362 | 0.5244 | 0.7175 | 0.5965 (0.4) |
| 2-sentence windows (shipped) | 0.4397 | 0.8383 | 0.5769 | 0.7403 | 0.6157 (0.42) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 34.2 | 11.8 | 54.0 |
| Hallucinated claims | 10.2 | 6.0 | 83.8 |

## Retrieval (doc-level, k=5)

Recall@5 0.9392 · MRR 0.8875 · NDCG@5 0.9635 · Hit@5 1.0