"""Learn the signal fusion on a validation report and apply it once to a test report.

    python evaluation/learned_fusion.py \
        --val evaluation/results/tune_val_small_report.json \
        --test evaluation/results/ragbench_report.json \
        --out evaluation/results/ragbench_learned_fusion.json

Features are the raw detector scores run_review2_eval.py saved per claim: NLI, BERTScore
and cosine on evidence windows, plus NLI and BERTScore on whole chunks. Each model is fit
on the validation claims only. Its decision threshold is chosen on 5-fold cross-validated
validation predictions, once for best accuracy and once for best F1. The test claims are
scored once and never used for fitting or threshold choice.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc, precision_recall_f1

FEATURES = ("nli", "bert", "cos", "nli_chunk", "bert_chunk")
MODELS = {
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "gradient boosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, random_state=0),
}


def load(path: Path):
    rows = json.loads(path.read_text())["per_claim"]
    X = np.array([[r[f] for f in FEATURES] for r in rows])
    y = np.array([r["y"] for r in rows])
    return X, y


def metrics(y, prob, thr):
    m = precision_recall_f1(y.tolist(), (prob >= thr).astype(int).tolist())
    m["auroc"] = auroc(y.tolist(), prob.tolist())
    m["threshold"] = thr
    return m


def pick_threshold(y, prob, key):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return float(max(grid, key=lambda t: precision_recall_f1(
        y.tolist(), (prob >= t).astype(int).tolist())[key]))


parser = argparse.ArgumentParser()
parser.add_argument("--val", type=Path, required=True)
parser.add_argument("--test", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

Xv, yv = load(args.val)
Xt, yt = load(args.test)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

result = {
    "val_report": str(args.val), "test_report": str(args.test), "features": FEATURES,
    "val_claims": len(yv), "test_claims": len(yt), "test_hallucinated": int(yt.sum()),
    "test_majority_class_accuracy": round(float(1 - yt.mean()), 4),
    "models": {},
}
for name, make in MODELS.items():
    oof = cross_val_predict(make(), Xv, yv, cv=cv, method="predict_proba")[:, 1]
    model = make().fit(Xv, yv)
    prob = model.predict_proba(Xt)[:, 1]
    result["models"][name] = {
        objective: metrics(yt, prob, pick_threshold(yv, oof, key))
        for objective, key in (("best_accuracy_on_val", "accuracy"), ("best_f1_on_val", "f1"))
    }

args.out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
