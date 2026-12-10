# RAGBench expertqa test, NLI fine-tuned on the train split

199 questions / 1361 labelled claims (483 hallucinated) · 1160-chunk index · weights (0.45, 0.35, 0.2) · thresholds 0.75/0.5

## Overall (positive class = hallucinated)

| P | R | F1 | AUC-ROC | Acc |
|---|---|---|---|---|
| 0.5809 | 0.6687 | 0.6218 | 0.7662 | 0.7112 |

## Ablation

| Config | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| NLI only | 0.552 | 0.7474 | 0.635 | 0.7667 | 0.6454 (0.88) |
| BERTScore only | 0.0 | 0.0 | 0.0 | 0.7036 | 0.6067 (0.8) |
| Cosine only | 0.5056 | 0.47 | 0.4871 | 0.6801 | 0.5969 (0.62) |
| NLI + BERTScore | 0.5747 | 0.6687 | 0.6182 | 0.7654 | 0.6462 (0.72) |
| TrustRAG (all three) | 0.5809 | 0.6687 | 0.6218 | 0.7662 | 0.6523 (0.7) |

## Evidence windows vs whole-chunk premises (all three signals)

| Premise | P | R | F1 @0.50 | AUC | best-F1 (thr) |
|---|---|---|---|---|---|
| whole 512-token chunk | 0.512 | 0.7039 | 0.5929 | 0.7265 | 0.623 (0.71) |
| 2-sentence windows (shipped) | 0.5809 | 0.6687 | 0.6218 | 0.7662 | 0.6523 (0.7) |

## Tri-state distribution (% of claims)

| Claim type | Supported | Weak | Hallucinated |
|---|---|---|---|
| Supported claims | 57.1 | 16.4 | 26.5 |
| Hallucinated claims | 15.3 | 17.8 | 66.9 |

## Retrieval (doc-level, k=5)

Recall@5 0.8884 · MRR 0.8606 · NDCG@5 0.9587 · Hit@5 0.9679