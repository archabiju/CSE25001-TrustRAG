"""Choose the hallucination threshold per RAGBench config on validation, report test.

    python evaluation/threshold_per_config.py [--variant ft] expertqa covidqa hotpotqa msmarco techqa emanual

Reads suite_<config>_<variant>_documents_validation_report.json and suite_<config>_<variant>_documents_report.json
(written by run_ragbench_suite.sh). For each config the support-score threshold with the
best validation F1 is applied unchanged to that config's test claims: a claim is
hallucinated when support < threshold, exactly as the pipeline classifies. Test claims are
never used to pick a threshold. Writes evaluation/results/suite_thresholds_report.json
(suite_<variant>_thresholds_report.json for variants other than ft).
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
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def scores(path):
    rows = json.loads(path.read_text())["per_claim"]
    return [r["y"] for r in rows], np.array([r["support"] for r in rows])


def at(y, support, thr):
    m = precision_recall_f1(y, (support < thr).astype(int).tolist())
    m["auroc"] = auroc(y, (1 - support).tolist())
    return m


parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="ft")
parser.add_argument("configs", nargs="+")
args = parser.parse_args()

report, pooled_y, pooled_pred, pooled_score = {"variant": args.variant, "configs": {}}, [], [], []
for config in args.configs:
    yv, sv = scores(RESULTS / f"suite_{config}_{args.variant}_documents_validation_report.json")
    yt, st = scores(RESULTS / f"suite_{config}_{args.variant}_documents_report.json")
    thr = float(max(GRID, key=lambda t: precision_recall_f1(yv, (sv < t).astype(int).tolist())["f1"]))
    test = at(yt, st, thr)
    report["configs"][config] = {
        "threshold_from_validation": thr,
        "validation_f1": at(yv, sv, thr)["f1"],
        "test": test,
        "test_majority_class_accuracy": round(1 - sum(yt) / len(yt), 4),
    }
    pooled_y += yt
    pooled_pred += (st < thr).astype(int).tolist()
    pooled_score += (1 - st).tolist()
    print(f"{config:9s} thr {thr:.2f} | test P {test['precision']:.3f} R {test['recall']:.3f} "
          f"F1 {test['f1']:.3f} Acc {test['accuracy']:.3f} AUC {test['auroc']:.3f}")

pooled = precision_recall_f1(pooled_y, pooled_pred)
pooled["auroc"] = auroc(pooled_y, pooled_score)
pooled["majority_class_accuracy"] = round(1 - sum(pooled_y) / len(pooled_y), 4)
report["pooled_test"] = pooled
print("pooled", json.dumps(pooled))
out = "suite_thresholds_report.json" if args.variant == "ft" else f"suite_{args.variant}_thresholds_report.json"
(RESULTS / out).write_text(json.dumps(report, indent=2))
