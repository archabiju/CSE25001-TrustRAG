# RAGBench expertqa test, nli-deberta-v3-base fine-tuned on 6 configs, own-document context

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6349 | 0.4969 | 0.5575 | 0.7723 | 0.7201 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5897 | 0.5714 | 0.5804 | 0.7688 | 0.6287 (0.88) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.5271 | 0.4638 | 0.4934 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.6309 | 0.499 | 0.5572 | 0.7696 | 0.6393 (0.85) |
| TrustRAG (all three) | 0.6349 | 0.4969 | 0.5575 | 0.7723 | 0.6488 (0.8) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5229 | 0.6149 | 0.5652 | 0.7338 | 0.6065 (0.75) |
| 2-sentence windows (shipped) | 0.6349 | 0.4969 | 0.5575 | 0.7723 | 0.6488 (0.8) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 66.9 | 17.4 | 15.7 |
| Hallucinated claims | 25.5 | 24.8 | 49.7 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679