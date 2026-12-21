# Claims where `review3_corrected_nli` disagrees with the hand label

18 of 109 claims. Weights 0.45/0.35/0.20; SUPPORTED >= 0.75 > WEAKLY_SUPPORTED >= 0.50 > HALLUCINATED.

| claim_no | error_type | question | claim | label | predicted | support | nli | bertscore | cosine | predicted_review4_nli_large_mnli | support_review4_nli_large_mnli |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | false_alarm | Why is RAG not a guarantee against hallucination? | Hallucination-detection layers check after generation whether each sentence is backed by the retrieved evidence. | SUPPORTED | HALLUCINATED | 0.4062 | 0.0016 | 0.7881 | 0.648 | HALLUCINATED | 0.4045 |
| 23 | false_alarm | How is semantic search better than keyword search? | Semantic search can retrieve a relevant passage even when the query and passage share almost no exact words. | SUPPORTED | HALLUCINATED | 0.3795 | 0.0092 | 0.7571 | 0.552 | HALLUCINATED | 0.3792 |
| 35 | false_alarm | What is hallucination in large language models? | Language models are trained to predict plausible next tokens, not to verify truth. | SUPPORTED | HALLUCINATED | 0.4203 | 0.0031 | 0.8899 | 0.5374 | SUPPORTED | 0.8672 |
| 66 | false_alarm | What is word-level saliency? | Word saliency removes a word and recomputes similarity to see how much the word contributes. | SUPPORTED | HALLUCINATED | 0.3615 | 0.0094 | 0.7577 | 0.4605 | HALLUCINATED | 0.3621 |
| 67 | false_alarm | What is word-level saliency? | A sharp drop in similarity after removing a word means the word anchors the claim to the source. | SUPPORTED | HALLUCINATED | 0.3526 | 0.0185 | 0.7543 | 0.4013 | HALLUCINATED | 0.3543 |
| 96 | false_alarm | Which error is more costly in hallucination detection? | Reporting only accuracy on an imbalanced test set can be misleading. | SUPPORTED | HALLUCINATED | 0.4694 | 0.2435 | 0.8008 | 0.3978 | SUPPORTED | 0.8128 |
| 107 | false_alarm | How can prompts reduce hallucination? | Labelling each retrieved passage with its source and page helps the model cite correctly. | SUPPORTED | HALLUCINATED | 0.3282 | 0.0012 | 0.7695 | 0.2918 | HALLUCINATED | 0.3257 |
| 108 | false_alarm | How can prompts reduce hallucination? | Lowering the generation temperature reduces the tendency to embellish. | SUPPORTED | HALLUCINATED | 0.2913 | 0.0006 | 0.7172 | 0.1999 | HALLUCINATED | 0.2999 |
| 16 | missed | What is a sentence embedding? | Sentence embeddings only capture which words appear in a text, like bag-of-words. | HALLUCINATED | WEAKLY_SUPPORTED | 0.5679 | 0.3642 | 0.8324 | 0.5631 | HALLUCINATED | 0.4045 |
| 27 | missed | What is FAISS? | FAISS requires a separate database server and credentials to operate. | HALLUCINATED | SUPPORTED | 0.7539 | 0.9646 | 0.7775 | 0.2384 | HALLUCINATED | 0.314 |
| 39 | missed | What is the difference between intrinsic and extrinsic hallucination? | Intrinsic hallucinations are claims that are invented from the model's training data. | HALLUCINATED | WEAKLY_SUPPORTED | 0.6859 | 0.5809 | 0.8439 | 0.6455 | HALLUCINATED | 0.4596 |
| 57 | missed | What is BERTScore? | BERTScore counts shared n-grams between candidate and reference text. | HALLUCINATED | SUPPORTED | 0.8617 | 0.9833 | 0.7973 | 0.7009 | HALLUCINATED | 0.4431 |
| 73 | missed | What is the three-state decision scheme? | A score below the medium threshold is classified as Weakly Supported. | HALLUCINATED | SUPPORTED | 0.7892 | 0.9108 | 0.8206 | 0.4606 | HALLUCINATED | 0.3852 |
| 76 | missed | When is an entire response blocked? | A response is blocked as soon as any single sentence is classified as Hallucinated. | HALLUCINATED | SUPPORTED | 0.8295 | 0.9793 | 0.7825 | 0.5746 | SUPPORTED | 0.7868 |
| 91 | missed | What do precision and recall measure for hallucination detection? | Precision is the fraction of all hallucinated claims that the system caught. | HALLUCINATED | SUPPORTED | 0.8071 | 0.8667 | 0.8218 | 0.6471 | SUPPORTED | 0.8633 |
| 94 | missed | What does AUROC measure? | An AUROC of 0.5 means the two classes are perfectly separable. | HALLUCINATED | WEAKLY_SUPPORTED | 0.5427 | 0.4786 | 0.7989 | 0.2385 | HALLUCINATED | 0.3259 |
| 81 | weak_on_supported | What is chunking and why does it matter? | Chunks that are too small lose context needed to interpret a sentence. | SUPPORTED | WEAKLY_SUPPORTED | 0.7044 | 0.6595 | 0.8135 | 0.6143 | SUPPORTED | 0.8622 |
| 105 | weak_on_supported | Why is prompt engineering not enough to prevent hallucination? | Prompt engineering is a first line of defense while independent verification catches what the prompt failed to prevent. | SUPPORTED | WEAKLY_SUPPORTED | 0.6924 | 0.6439 | 0.8289 | 0.5626 | SUPPORTED | 0.8615 |
