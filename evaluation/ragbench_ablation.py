"""Verification-component ablation on the pooled RAGBench test claims.

    python evaluation/ragbench_ablation.py --variant mnlil expertqa covidqa hotpotqa msmarco techqa emanual

Reads suite_<config>_<variant>_documents[_validation]_report.json. Each row's decision
threshold is chosen on the pooled validation claims (best F1, and separately best accuracy)
and applied once to the pooled test claims. Fixed-weight rows use the paper's weights
0.45/0.35/0.20 (NLI + BERTScore renormalised to 0.45/0.35). Learned-fusion rows are read
from minicheck_fusion.py output when it exists.
Writes evaluation/results/ragbench_ablation_<variant>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc, precision_recall_f1

RESULTS = ROOT / "evaluation" / "results"
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="mnlil")
parser.add_argument("--fusion", help="minicheck_fusion_<name>.json to add learned rows from.")
parser.add_argument("configs", nargs="+")
args = parser.parse_args()


def pooled(split):
    suffix = "_validation" if split == "validation" else ""
    rows = [r for c in args.configs for r in json.loads(
        (RESULTS / f"suite_{c}_{args.variant}_documents{suffix}_report.json").read_text())["per_claim"]]
    S = {k: np.array([r[k] for r in rows]) for k in ("nli", "bert", "cos", "support")}
    S["nli_bert"] = (0.45 * S["nli"] + 0.35 * S["bert"]) / 0.80
    return S, np.array([r["y"] for r in rows])


Sv, yv = pooled("validation")
St, yt = pooled("test")
names = {"NLI only": "nli", "BERTScore only": "bert", "Cosine only": "cos",
         "NLI + BERTScore (fixed weights)": "nli_bert", "TrustRAG, all three (fixed weights)": "support"}


def score(y, s, thr):
    m = precision_recall_f1(y.tolist(), (s < thr).astype(int).tolist())
    m["auroc"] = auroc(y.tolist(), (1 - s).tolist())
    m["threshold"] = float(thr)
    return m


report = {"variant": args.variant, "configs": args.configs, "test_claims": int(len(yt)),
          "test_hallucinated": int(yt.sum()), "never_flag_accuracy": round(float(1 - yt.mean()), 4),
          "rows": {}}
for key in ("f1", "accuracy"):
    for name, col in names.items():
        thr = max(GRID, key=lambda t: precision_recall_f1(yv.tolist(), (Sv[col] < t).astype(int).tolist())[key])
        report["rows"].setdefault(name, {})[f"best_{key}"] = score(yt, St[col], thr)

fusion_file = RESULTS / f"minicheck_fusion_{args.fusion or args.variant}.json"
if fusion_file.exists():
    systems = json.loads(fusion_file.read_text())["systems"]
    for src, name in (("TrustRAG signals", "TrustRAG, all three (learned fusion)"),
                      ("MiniCheck + TrustRAG signals", "TrustRAG + MiniCheck (learned fusion)")):
        report["rows"][name] = {f"best_{k}": {**systems[src][f"one_threshold_best_{k}"]["pooled"],
                                              "threshold": systems[src][f"one_threshold_best_{k}"]["threshold"]}
                                for k in ("f1", "accuracy")}

(RESULTS / f"ragbench_ablation_{args.fusion or args.variant}.json").write_text(json.dumps(report, indent=2))
print(f"{len(yt)} test claims, {int(yt.sum())} hallucinated, never-flag accuracy {report['never_flag_accuracy']}")
for key in ("f1", "accuracy"):
    print(f"\nThreshold chosen on validation for best {key}")
    print("| Configuration | P | R | F1 | Acc | AUC |\n|---|---|---|---|---|---|")
    for name, row in report["rows"].items():
        m = row[f"best_{key}"]
        print(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['accuracy']:.3f} | {m['auroc']:.3f} |")
