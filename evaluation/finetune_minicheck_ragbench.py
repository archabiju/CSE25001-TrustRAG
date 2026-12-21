"""Fine-tune MiniCheck-DeBERTa-v3-Large on RAGBench training splits.

    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python evaluation/finetune_minicheck_ragbench.py \
        --config expertqa covidqa hotpotqa msmarco techqa emanual --max-examples-per-config 500

Only train splits are used; validation and test stay untouched. Pairs follow MiniCheck's
inference format (minicheck_scores.py): an item's documents are joined and split into
~400-word chunks, and a claim is scored against each chunk (label 1 = supported).

* hallucinated claim -> its 4 most similar chunks (Sentence-BERT) are labelled 0, since
                        no document supports it
* supported claim    -> chunks containing an annotated supporting sentence are labelled 1;
                        other chunks are skipped because their label is unknown

10% of the training questions are held out and scored as at inference (max support over
all chunks) to pick the epoch. The best checkpoint is saved with its tokenizer and can be
passed to minicheck_scores.py --model.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc
from src.retrieval.embedder import Embedder

parser = argparse.ArgumentParser()
parser.add_argument("--config", nargs="+", required=True)
parser.add_argument("--max-examples-per-config", type=int)
parser.add_argument("--base-model", default="lytang/MiniCheck-DeBERTa-v3-Large")
parser.add_argument("--out", type=Path, default=ROOT / "models" / "finetuned" / "minicheck-deberta-v3-large-ragbench")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--chunk-words", type=int, default=400)
parser.add_argument("--negatives-per-claim", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
SUPPORTED, UNSUPPORTED = 1, 0


def chunks(text):
    words = text.split()
    return [" ".join(words[i:i + args.chunk_words]) for i in range(0, len(words), args.chunk_words)] or [""]


embedder = Embedder()
train_pairs, holdout = [], []
skipped = 0
for config in args.config:
    ds = load_dataset("rungalileo/ragbench", config, split="train")
    order = list(range(len(ds)))
    random.shuffle(order)
    order = order[: args.max_examples_per_config]
    held = set(order[: len(order) // 10])
    print(f"  {config}: {len(order)} train examples ({len(held)} held out)", flush=True)
    for idx in order:
        ex = ds[idx]
        keys = [k for k, _ in ex["response_sentences"]]
        unsupported = set(ex["unsupported_response_sentence_keys"])
        if not ex["documents"] or not keys or not unsupported.issubset(keys):
            skipped += 1
            continue
        parts = chunks("\n".join(ex["documents"]))
        doc_sentence = {k: " ".join(t.split()) for doc in ex["documents_sentences"] for k, t in doc}
        supporting = {s["response_sentence_key"]: s["supporting_sentence_keys"]
                      for s in ex["sentence_support_information"]}
        part_vecs = embedder.embed(parts)
        for key, claim in ex["response_sentences"]:
            hallucinated = key in unsupported
            if idx in held:
                holdout.append((claim, parts, int(hallucinated)))
                continue
            if hallucinated:
                sims = part_vecs @ np.asarray(embedder.embed_query(claim)).reshape(-1)
                train_pairs += [(parts[i], claim, UNSUPPORTED)
                                for i in np.argsort(-sims)[: args.negatives_per_claim]]
                continue
            evidence = [doc_sentence[k][:60] for k in supporting.get(key, []) if k in doc_sentence]
            evidence = [e for e in evidence if len(e.split()) >= 3]
            train_pairs += [(p, claim, SUPPORTED) for p in parts if any(e in p for e in evidence)]

tokenizer = AutoTokenizer.from_pretrained(args.base_model)
model = AutoModelForSequenceClassification.from_pretrained(args.base_model)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
counts = {"supported": sum(p[2] == SUPPORTED for p in train_pairs),
          "unsupported": sum(p[2] == UNSUPPORTED for p in train_pairs)}
print(f"train pairs {len(train_pairs)} {counts} | holdout claims {len(holdout)} | "
      f"skipped examples {skipped} | device {device}", flush=True)


def encode(premises, claims):
    return tokenizer(premises, claims, truncation="only_first", max_length=512,
                     padding=True, return_tensors="pt").to(device)


@torch.no_grad()
def holdout_auroc():
    model.eval()
    flat = [(i, p, c) for i, (c, ps, _) in enumerate(holdout) for p in ps]
    best = np.zeros(len(holdout))
    for s in range(0, len(flat), 16):
        batch = flat[s:s + 16]
        probs = model(**encode([p for _, p, _ in batch], [c for _, _, c in batch])).logits.softmax(-1)
        for (i, _, _), prob in zip(batch, probs[:, SUPPORTED].tolist()):
            best[i] = max(best[i], prob)
    return auroc([h for _, _, h in holdout], (1 - best).tolist())


steps = math.ceil(len(train_pairs) / args.batch_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps * args.epochs), steps * args.epochs)
history = [{"epoch": 0, "holdout_auroc": holdout_auroc()}]
print(f"epoch 0 (released MiniCheck) holdout AUROC {history[0]['holdout_auroc']}", flush=True)
best_auc, t0 = history[0]["holdout_auroc"], time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    random.shuffle(train_pairs)
    total = 0.0
    for step in range(steps):
        batch = train_pairs[step * args.batch_size:(step + 1) * args.batch_size]
        loss = model(**encode([p for p, _, _ in batch], [c for _, c, _ in batch]),
                     labels=torch.tensor([lab for _, _, lab in batch], device=device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total += loss.item()
        if step % 200 == 0:
            print(f"  epoch {epoch} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    auc = holdout_auroc()
    history.append({"epoch": epoch, "train_loss": round(total / steps, 4), "holdout_auroc": auc})
    print(f"epoch {epoch} loss {total / steps:.4f} holdout AUROC {auc} ({time.time() - t0:.0f}s)", flush=True)
    if auc > best_auc:
        best_auc = auc
        args.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)

summary = {"config": args.config, "max_examples_per_config": args.max_examples_per_config,
           "base_model": args.base_model, "split": "train", "holdout_fraction": 0.1,
           "train_pairs": len(train_pairs), "pair_labels": counts, "holdout_claims": len(holdout),
           "skipped_examples": skipped, "epochs": args.epochs, "batch_size": args.batch_size,
           "lr": args.lr, "chunk_words": args.chunk_words, "history": history,
           "best_holdout_auroc": best_auc,
           "saved": str(args.out) if best_auc > history[0]["holdout_auroc"] else None}
(ROOT / "evaluation" / "results" / "finetune_minicheck_ragbench.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
