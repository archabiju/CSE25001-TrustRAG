"""Fine-tune the NLI cross-encoder on a RAGBench training split.

    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python evaluation/finetune_nli_ragbench.py --config expertqa
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python evaluation/finetune_nli_ragbench.py \
        --config expertqa covidqa hotpotqa msmarco techqa emanual --max-examples-per-config 800 --epochs 2

Run evaluation/build_ragbench_benchmark.py first so the dataset is in the local cache.

Only the train split is used; validation and test stay untouched. Training pairs mirror
how NLIDetector verifies a claim: the claim against its top-n evidence windows (built by
EvidenceWindows from the example's own documents).

* hallucinated claim -> every top-n window is labelled neutral (no document supports it)
* supported claim    -> windows containing an annotated supporting sentence, plus the
                        supporting sentences themselves, are labelled entailment; other
                        windows are skipped because their label is unknown

10% of the training questions are held out to pick the epoch, scored the way the
pipeline scores (max entailment over the top-n windows). The best checkpoint is saved
with its tokenizer so it can be passed to run_review2_eval.py --nli-model.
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
from src.detection.evidence_windows import EvidenceWindows
from src.retrieval.embedder import Embedder

parser = argparse.ArgumentParser()
parser.add_argument("--config", nargs="+", default=["expertqa"],
                    help="One or more RAGBench configs; their train splits are combined.")
parser.add_argument("--max-examples-per-config", type=int,
                    help="Use at most N train examples per config (seeded shuffle).")
parser.add_argument("--base-model", default="cross-encoder/nli-deberta-v3-small")
parser.add_argument("--out", type=Path)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--max-len", type=int, default=256)
parser.add_argument("--top-n", type=int, default=4)
parser.add_argument("--window-size", type=int, default=2)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
name = "-".join(args.config) if len(args.config) < 3 else f"{len(args.config)}configs"
model_tag = args.base_model.rstrip("/").split("/")[-1]
out = args.out or ROOT / "models" / "finetuned" / f"{model_tag}-ragbench-{name}"
if model_tag != "nli-deberta-v3-small":
    name = f"{model_tag}_{name}"

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

tokenizer = AutoTokenizer.from_pretrained(args.base_model)
model = AutoModelForSequenceClassification.from_pretrained(args.base_model)
label_id = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
ENTAIL, NEUTRAL = label_id["entailment"], label_id["neutral"]

embedder = Embedder()
examples = []
for config in args.config:
    ds = load_dataset("rungalileo/ragbench", config, split="train")
    order = list(range(len(ds)))
    random.shuffle(order)
    order = order[: args.max_examples_per_config]
    holdout = set(order[: len(order) // 10])
    examples += [(config, i, i in holdout, ds) for i in order]
    print(f"  {config}: {len(order)} train examples ({len(holdout)} held out)", flush=True)

train_pairs, holdout_claims = [], []
skipped = 0
for n, (config, idx, held_out, ds) in enumerate(examples):
    if n % 500 == 0:
        print(f"  building pairs: example {n}/{len(examples)}", flush=True)
    ex = ds[idx]
    keys = [k for k, _ in ex["response_sentences"]]
    unsupported = set(ex["unsupported_response_sentence_keys"])
    if not ex["documents"] or not keys or not unsupported.issubset(keys):
        skipped += 1
        continue
    doc_sentence = {k: t for doc in ex["documents_sentences"] for k, t in doc}
    supporting = {s["response_sentence_key"]: s["supporting_sentence_keys"]
                  for s in ex["sentence_support_information"]}
    ev = EvidenceWindows([{"text": d} for d in ex["documents"]], embedder, args.window_size)
    for key, claim in ex["response_sentences"]:
        windows = ev.top(claim, args.top_n)
        if not windows:
            continue
        hallucinated = key in unsupported
        if held_out:
            holdout_claims.append((claim, windows, int(hallucinated)))
            continue
        if hallucinated:
            train_pairs += [(w, claim, NEUTRAL) for w in windows]
            continue
        evidence = [doc_sentence[k].strip() for k in supporting.get(key, []) if k in doc_sentence]
        evidence = [e for e in evidence if len(e.split()) >= 3]
        if not evidence:
            continue
        train_pairs += [(w, claim, ENTAIL) for w in windows
                        if any(e[:60] in w for e in evidence)]
        train_pairs.append((" ".join(evidence[:3]), claim, ENTAIL))

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
counts = {"entailment": sum(p[2] == ENTAIL for p in train_pairs),
          "neutral": sum(p[2] == NEUTRAL for p in train_pairs)}
print(f"train pairs {len(train_pairs)} {counts} | holdout claims {len(holdout_claims)} | "
      f"skipped examples {skipped} | device {device}", flush=True)


def encode(premises, hypotheses):
    return tokenizer(premises, hypotheses, truncation=True, max_length=args.max_len,
                     padding=True, return_tensors="pt").to(device)


@torch.no_grad()
def holdout_auroc():
    model.eval()
    flat = [(i, w, c) for i, (c, ws, _) in enumerate(holdout_claims) for w in ws]
    best = np.zeros(len(holdout_claims))
    for s in range(0, len(flat), 64):
        batch = flat[s:s + 64]
        probs = model(**encode([w for _, w, _ in batch], [c for _, _, c in batch])).logits.softmax(-1)
        for (i, _, _), p in zip(batch, probs[:, ENTAIL].tolist()):
            best[i] = max(best[i], p)
    y = [h for _, _, h in holdout_claims]
    return auroc(y, (1 - best).tolist())


steps_per_epoch = math.ceil(len(train_pairs) / args.batch_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)
history = [{"epoch": 0, "holdout_auroc": holdout_auroc()}]
print(f"epoch 0 (base model) holdout AUROC {history[0]['holdout_auroc']}", flush=True)
best_auc = history[0]["holdout_auroc"]
t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    random.shuffle(train_pairs)
    total = 0.0
    for step in range(steps_per_epoch):
        batch = train_pairs[step * args.batch_size:(step + 1) * args.batch_size]
        enc = encode([p for p, _, _ in batch], [h for _, h, _ in batch])
        labels = torch.tensor([lab for _, _, lab in batch], device=device)
        loss = model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total += loss.item()
        if step % 200 == 0:
            print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
    auc = holdout_auroc()
    history.append({"epoch": epoch, "train_loss": round(total / steps_per_epoch, 4), "holdout_auroc": auc})
    print(f"epoch {epoch} loss {total / steps_per_epoch:.4f} holdout AUROC {auc} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if auc > best_auc:
        best_auc = auc
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)

summary = {"config": args.config, "max_examples_per_config": args.max_examples_per_config,
           "base_model": args.base_model, "split": "train",
           "holdout_fraction": 0.1, "train_pairs": len(train_pairs), "pair_labels": counts,
           "holdout_claims": len(holdout_claims), "skipped_examples": skipped,
           "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
           "max_len": args.max_len, "top_n": args.top_n, "window_size": args.window_size,
           "history": history, "best_holdout_auroc": best_auc,
           "saved": str(out) if best_auc > history[0]["holdout_auroc"] else None}
(ROOT / "evaluation" / "results" / f"finetune_nli_{name}.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
