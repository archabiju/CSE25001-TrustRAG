"""Combine MiniCheck with TrustRAG's signals: fit on validation, report test once.

    python evaluation/minicheck_fusion.py --variant ftbase expertqa covidqa hotpotqa msmarco techqa emanual
    python evaluation/minicheck_fusion.py --variant ftbase mnlil -- expertqa covidqa ...

Several --variant values stack each variant's TrustRAG signals as separate features.

Inputs per config and split: the run_review2_eval.py report
(suite_<config>_<variant>_documents[_validation]_report.json) and minicheck_scores.py
output (minicheck_<config>_<split>.json), aligned claim by claim.

Systems compared on test:
* TrustRAG signals only, MiniCheck only, and MiniCheck + TrustRAG signals
* each with (a) one threshold for all configs and (b) one threshold per config
Models are fit on the pooled validation claims. Every threshold is chosen on 5-fold
cross-validated validation predictions (best accuracy, and separately best F1); test
claims are never used for fitting or threshold choice.
Writes evaluation/results/minicheck_fusion_<variant>[+<variant>...].json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc, precision_recall_f1

RESULTS = ROOT / "evaluation" / "results"
TRUSTRAG = ("nli", "bert", "cos", "nli_chunk", "bert_chunk")
GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)

parser = argparse.ArgumentParser()
parser.add_argument("--variant", nargs="+", default=["ftbase"])
parser.add_argument("--minicheck-prefix", default="minicheck",
                    help="Score files written by minicheck_scores.py --out-prefix.")
parser.add_argument("configs", nargs="+")
args = parser.parse_args()


def load(config, split):
    suffix = "_validation" if split == "validation" else ""
    mc = json.loads((RESULTS / f"{args.minicheck_prefix}_{config}_{split}.json").read_text())
    features = []
    for variant in args.variant:
        rows = json.loads((RESULTS / f"suite_{config}_{variant}_documents{suffix}_report.json").read_text())["per_claim"]
        if [r["claim"] for r in rows] != mc["claims"] or [r["y"] for r in rows] != mc["y"]:
            raise SystemExit(f"{config} {split} {variant}: report claims do not align with the MiniCheck scores")
        features.append([[r[f] for f in TRUSTRAG] for r in rows])
    X = np.hstack([np.array(f) for f in features] + [np.array(mc["support"]).reshape(-1, 1)])
    return X, np.array(mc["y"]), np.array([config] * len(rows))


def stack(split):
    parts = [load(c, split) for c in args.configs]
    return (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]))


Xv, yv, cv_cfg = stack("validation")
Xt, yt, ct_cfg = stack("test")
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def best_thr(y, prob, key):
    return float(max(GRID, key=lambda t: precision_recall_f1(y.tolist(), (prob >= t).astype(int).tolist())[key]))


def metrics(y, pred, prob):
    m = precision_recall_f1(y.tolist(), pred.tolist())
    m["auroc"] = auroc(y.tolist(), prob.tolist())
    return m


def gb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0)


systems = {}
n_trustrag = len(TRUSTRAG) * len(args.variant)
cols = {"TrustRAG signals": list(range(n_trustrag)), "MiniCheck + TrustRAG signals": list(range(n_trustrag + 1))}
for name, idx in cols.items():
    oof = cross_val_predict(gb(), Xv[:, idx], yv, cv=folds, method="predict_proba")[:, 1]
    prob = gb().fit(Xv[:, idx], yv).predict_proba(Xt[:, idx])[:, 1]
    systems[name] = (oof, prob, float(auroc(yv.tolist(), oof.tolist())))
systems["MiniCheck only"] = (1 - Xv[:, -1], 1 - Xt[:, -1], float(auroc(yv.tolist(), (1 - Xv[:, -1]).tolist())))

variants = "+".join(args.variant)
report = {"variant": variants, "configs": args.configs, "val_claims": int(len(yv)),
          "test_claims": int(len(yt)), "test_hallucinated": int(yt.sum()),
          "test_majority_class_accuracy": round(float(1 - yt.mean()), 4), "systems": {}}
for name, (oof, prob, val_auc) in systems.items():
    entry = {"validation_cv_auroc": round(val_auc, 4)}
    for key in ("accuracy", "f1"):
        thr = best_thr(yv, oof, key)
        entry[f"one_threshold_best_{key}"] = {"threshold": thr, "pooled": metrics(yt, (prob >= thr).astype(int), prob)}
        pred = np.zeros_like(yt)
        per = {}
        for c in args.configs:
            v, t = cv_cfg == c, ct_cfg == c
            tc = best_thr(yv[v], oof[v], key)
            pred[t] = (prob[t] >= tc).astype(int)
            per[c] = {"threshold": tc, **metrics(yt[t], pred[t], prob[t])}
        entry[f"per_config_threshold_best_{key}"] = {"pooled": metrics(yt, pred, prob), "per_config": per}
    report["systems"][name] = entry
    for k in ("one_threshold_best_accuracy", "per_config_threshold_best_accuracy",
              "one_threshold_best_f1", "per_config_threshold_best_f1"):
        p = entry[k]["pooled"]
        print(f"{name:30s} {k:36s} P {p['precision']:.3f} R {p['recall']:.3f} F1 {p['f1']:.3f} "
              f"Acc {p['accuracy']:.3f} AUC {p['auroc']:.3f} | val CV AUC {val_auc:.3f}")
print("test majority-class accuracy", report["test_majority_class_accuracy"])
(RESULTS / f"{args.minicheck_prefix}_fusion_{variants}.json").write_text(json.dumps(report, indent=2))
