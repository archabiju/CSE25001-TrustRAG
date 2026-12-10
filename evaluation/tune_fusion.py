"""Pick fusion weights and the hallucination threshold on a validation report.

    python evaluation/tune_fusion.py evaluation/results/tune_val_small_report.json

Reads the per-claim NLI, BERTScore and cosine scores that run_review2_eval.py saved,
searches weights (summing to 1, step 0.05) and the MEDIUM threshold (step 0.01), and
prints the setting with the best F1. Use a validation split here and apply the result
to the test split with --weights/--thresholds; never tune on the split you report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc, precision_recall_f1

parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
parser.add_argument("--high-gap", type=float, default=0.25,
                    help="HIGH threshold = MEDIUM + gap (the configured gap is 0.25).")
args = parser.parse_args()

rows = json.loads(args.report.read_text())["per_claim"]
y = np.array([r["y"] for r in rows])
nli, bert, cos = (np.array([r[k] for r in rows]) for k in ("nli", "bert", "cos"))

best = None
steps = np.round(np.arange(0, 1.0001, 0.05), 2)
for wn in steps:
    for wb in steps:
        wc = round(1 - wn - wb, 2)
        if wc < 0:
            continue
        support = wn * nli + wb * bert + wc * cos
        for thr in np.round(np.arange(0.30, 0.86, 0.01), 2):
            f1 = precision_recall_f1(y.tolist(), (support < thr).astype(int).tolist())["f1"]
            if best is None or f1 > best[0]:
                best = (f1, (float(wn), float(wb), wc), float(thr))

f1, w, thr = best
support = w[0] * nli + w[1] * bert + w[2] * cos
result = {
    "validation_report": str(args.report),
    "weights_nli_bert_cos": w,
    "thresholds": [round(min(thr + args.high_gap, 0.95), 2), thr],
    "validation_f1": f1,
    "validation_auroc": auroc(y.tolist(), (1 - support).tolist()),
}
print(json.dumps(result, indent=2))
