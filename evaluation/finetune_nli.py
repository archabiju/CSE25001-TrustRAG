"""Fine-tune the NLI cross-encoder on a RAGBench config's train split.

    python evaluation/finetune_nli.py --config expertqa --out models/nli-ragbench-expertqa

Training pairs come only from the train split; the validation split picks the best epoch.
The test split is never read here. For every response sentence:

* supported (key not in unsupported_response_sentence_keys, with supporting sentences):
    premise = its annotated supporting document sentences            -> ENTAILMENT
    premise = most similar 2-sentence window containing one of them  -> ENTAILMENT
* unsupported:
    premise = each of its two most similar 2-sentence windows         -> NEUTRAL

Windows are consecutive document sentences, like the evidence windows the pipeline
verifies at inference. The saved checkpoint keeps the base model's label mapping, so
run_review2_eval.py --nli-model <out> uses it without code changes.
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.detection.nli_detector import NLIDetector

WINDOW = 2
MAX_SUPPORT_SENTENCES = 4


def load_split(config, split):
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset

    return load_dataset("rungalileo/ragbench", config, split=split)


def build_pairs(ds, sbert, entail, neutral):
    pairs = []
    for ex in ds:
        sentences = [(k, t.strip()) for doc in ex["documents_sentences"] for k, t in doc]
        text_by_key = dict(sentences)
        windows = []
        for doc in ex["documents_sentences"]:
            for i in range(max(len(doc) - WINDOW + 1, 1)):
                part = doc[i:i + WINDOW]
                windows.append(({k for k, _ in part}, " ".join(t.strip() for _, t in part)))
        if not windows:
            continue
        unsupported = set(ex["unsupported_response_sentence_keys"])
        support = {s["response_sentence_key"]: s["supporting_sentence_keys"]
                   for s in ex["sentence_support_information"]}
        claims = [(k, t.strip()) for k, t in ex["response_sentences"]]
        wvec = sbert.encode([w for _, w in windows], normalize_embeddings=True, batch_size=64)
        cvec = sbert.encode([t for _, t in claims], normalize_embeddings=True, batch_size=64)
        for (key, claim), cv in zip(claims, cvec):
            order = np.argsort(-(wvec @ cv))
            if key in unsupported:
                for i in order[:2]:
                    pairs.append((windows[i][1], claim, neutral))
                continue
            keys = [k for k in support.get(key, []) if k in text_by_key]
            if not keys:
                continue
            pairs.append((" ".join(text_by_key[k] for k in keys[:MAX_SUPPORT_SENTENCES]), claim, entail))
            hit = next((i for i in order if windows[i][0] & set(keys)), None)
            if hit is not None:
                pairs.append((windows[hit][1], claim, entail))
    return pairs


def batches(pairs, size, shuffle):
    idx = list(range(len(pairs)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), size):
        yield [pairs[j] for j in idx[i:i + size]]


def run_epoch(model, tok, pairs, device, max_len, size, optim=None, sched=None):
    model.train(optim is not None)
    total, correct, loss_sum = 0, 0, 0.0
    for batch in batches(pairs, size, shuffle=optim is not None):
        enc = tok([p for p, _, _ in batch], [h for _, h, _ in batch], truncation=True,
                  max_length=max_len, padding=True, return_tensors="pt").to(device)
        labels = torch.tensor([y for _, _, y in batch], device=device)
        with torch.set_grad_enabled(optim is not None):
            out = model(**enc, labels=labels)
        if optim is not None:
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
        loss_sum += out.loss.item() * len(batch)
        correct += (out.logits.argmax(-1) == labels).sum().item()
        total += len(batch)
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="expertqa")
    parser.add_argument("--base", default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "nli-ragbench-expertqa")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base).to(device)
    labels = NLIDetector._resolve_label_mapping(model.config.id2label)
    entail, neutral = labels["ENTAILMENT"], labels["NEUTRAL"]

    sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    train = build_pairs(load_split(args.config, "train"), sbert, entail, neutral)
    val = build_pairs(load_split(args.config, "validation"), sbert, entail, neutral)
    count = lambda ps: {"pairs": len(ps), "entailment": sum(y == entail for *_, y in ps)}
    print(f"device {device} | train {count(train)} | validation {count(val)}", flush=True)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train) / args.batch_size)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)

    log, best = [], None
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, tok, train, device, args.max_len, args.batch_size, optim, sched)
        va_loss, va_acc = run_epoch(model, tok, val, device, args.max_len, 32)
        log.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                    "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4)})
        print(log[-1], flush=True)
        if best is None or va_loss < best:
            best = va_loss
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)

    meta = {"base": args.base, "config": args.config, "device": device, "train": count(train),
            "validation": count(val), "hyperparameters": {k: v for k, v in vars(args).items()
                                                          if k not in ("out",)}, "epochs": log,
            "selected_by": "lowest validation loss"}
    (args.out / "training_log.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
