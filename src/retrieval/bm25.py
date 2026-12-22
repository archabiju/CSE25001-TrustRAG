"""In-process Okapi BM25 inverted index used for hybrid dense + sparse retrieval."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, texts: list, k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        docs = [tokenize(t) for t in texts]
        self.N = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        df: Counter = Counter()
        postings = defaultdict(list)
        for i, doc in enumerate(docs):
            tf = Counter(doc)
            df.update(tf.keys())
            for term, freq in tf.items():
                postings[term].append((i, freq))
        self.postings = dict(postings)
        self.idf = {
            term: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }
        self.norm = self.k1 * (1.0 - self.b + self.b * self.dl / self.avgdl)

    def structure_bytes(self) -> int:
        n_postings = sum(len(v) for v in self.postings.values())
        # Two int32s per posting plus a rough allowance for the term dictionary.
        return n_postings * 8 + sum(len(t) for t in self.postings) + 8 * len(self.idf)

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        for term in tokenize(query):
            posts = self.postings.get(term)
            if not posts:
                continue
            idf = self.idf[term]
            for doc_id, freq in posts:
                scores[doc_id] += idf * (freq * (self.k1 + 1.0)) / (freq + self.norm[doc_id])
        return scores
