# RAGBench expertqa test, own-document context, fine-tuned NLI

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.6048 | 0.6211 | 0.6129 | 0.7811 | 0.7215 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.5734 | 0.7039 | 0.632 | 0.7801 | 0.6504 (0.67) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7081 | 0.6 (0.8) |
| Cosine only | 0.5271 | 0.4638 | 0.4934 | 0.7013 | 0.5986 (0.62) |
| NLI + BERTScore | 0.5952 | 0.6149 | 0.6049 | 0.7779 | 0.652 (0.84) |
| TrustRAG (all three) | 0.6048 | 0.6211 | 0.6129 | 0.7811 | 0.6528 (0.7) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.5326 | 0.677 | 0.5962 | 0.7497 | 0.6254 (0.74) |
| 2-sentence windows (shipped) | 0.6048 | 0.6211 | 0.6129 | 0.7811 | 0.6528 (0.7) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 60.8 | 16.9 | 22.3 |
| Hallucinated claims | 17.2 | 20.7 | 62.1 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679