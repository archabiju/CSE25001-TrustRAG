"""Score RAGBench claims with MiniCheck (Tang et al., EMNLP 2024), fully offline.

    HF_HUB_OFFLINE=1 python evaluation/minicheck_scores.py --split test expertqa techqa

MiniCheck-DeBERTa-v3-Large predicts whether a sentence is grounded in a document
(label 1 = supported). Following the MiniCheck package, each item's documents are
joined and split into ~400-word chunks, every claim is scored against every chunk, and
the highest support probability is kept. The model is used as released (no training).

Writes evaluation/results/minicheck_<config>_<split>.json: one score per claim, in the
same order as the claims in the benchmark's test_set.json (and in the per_claim lists of
run_review2_eval.py reports on that benchmark).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "evaluation" / "benchmarks" / "ragbench"
RESULTS = ROOT / "evaluation" / "results"

parser = argparse.ArgumentParser()
parser.add_argument("configs", nargs="+")
parser.add_argument("--split", default="test", choices=("test", "validation"))
parser.add_argument("--model", default="lytang/MiniCheck-DeBERTa-v3-Large")
parser.add_argument("--chunk-words", type=int, default=400)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--out-prefix", default="minicheck",
                    help="Output file prefix, e.g. minicheck_ft for a fine-tuned checkpoint.")
args = parser.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()


def chunks(text: str):
    words = text.split()
    return [" ".join(words[i:i + args.chunk_words]) for i in range(0, len(words), args.chunk_words)] or [""]


@torch.no_grad()
def support_probs(pairs):
    out = []
    for s in range(0, len(pairs), args.batch_size):
        batch = pairs[s:s + args.batch_size]
        enc = tokenizer([d for d, _ in batch], [c for _, c in batch], truncation="only_first",
                        max_length=512, padding=True, return_tensors="pt").to(device)
        out += model(**enc).logits.softmax(-1)[:, 1].tolist()
    return out


for config in args.configs:
    bench = BENCH / f"{config}_{args.split}"
    items = json.loads((bench / "test_set.json").read_text())
    t0, scores, labels, texts = time.time(), [], [], []
    for n, item in enumerate(items):
        doc = "\n".join((bench / "corpus" / name).read_text(encoding="utf-8") for name in item["documents"])
        parts = chunks(doc)
        claims = [c["text"] for c in item["claims"]]
        probs = support_probs([(p, c) for c in claims for p in parts])
        for i, claim in enumerate(item["claims"]):
            scores.append(round(max(probs[i * len(parts):(i + 1) * len(parts)]), 4))
            labels.append(int(claim["hallucinated"]))
            texts.append(claim["text"])
        if n % 50 == 0:
            print(f"  {config} {args.split}: {n}/{len(items)} items ({time.time() - t0:.0f}s)", flush=True)
    (RESULTS / f"{args.out_prefix}_{config}_{args.split}.json").write_text(json.dumps({
        "model": args.model, "config": config, "split": args.split, "chunk_words": args.chunk_words,
        "seconds": round(time.time() - t0, 1), "claims": texts, "y": labels, "support": scores,
    }, indent=1))
    print(f"done {config} {args.split} ({time.time() - t0:.0f}s)", flush=True)
