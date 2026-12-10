# RAGBench covidqa validation, fine-tuned NLI (6 configs), own-document context

267 questions / 418 labelled claims (40 hallucinated) · 948-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.25 | 0.025 | 0.0455 | 0.6821 | 0.8995 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.25 | 0.1 | 0.1429 | 0.7375 | 0.3054 (0.95) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.6222 | 0.2575 (0.85) |
| Cosine only | 0.1154 | 0.15 | 0.1304 | 0.5481 | 0.197 (0.81) |
| NLI + BERTScore | 0.1111 | 0.025 | 0.0408 | 0.7196 | 0.2971 (0.89) |
| TrustRAG (all three) | 0.25 | 0.025 | 0.0455 | 0.6821 | 0.2562 (0.86) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.0851 | 0.1 | 0.092 | 0.6382 | 0.2467 (0.82) |
| 2-sentence windows (shipped) | 0.25 | 0.025 | 0.0455 | 0.6821 | 0.2562 (0.86) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 90.7 | 8.5 | 0.8 |
| Hallucinated claims | 77.5 | 20.0 | 2.5 |

## Retrieval (doc-level, k=5)

Recall@5 0.6695 · MRR 0.6814 · NDCG@5 0.6067 · Hit@5 0.8359