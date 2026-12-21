"""Choose non-claim rules on validation and measure their effect on test.

    python evaluation/non_claim_filter.py --variant ftbase expertqa covidqa hotpotqa msmarco techqa emanual

A rule is kept when, on the pooled validation claims, at least --min-supported of the
sentences it removes are labelled supported. Kept rules are applied unchanged to the
test claims: a removed sentence is predicted "not hallucinated". Predictions use each
config's validation threshold from suite_<variant>_thresholds_report.json (suite_
thresholds_report.json for ft) and the default 0.5. The filter depends only on the
sentence text, so applying it to the saved per-claim scores gives the same result as
running it inside the pipeline. Writes evaluation/results/non_claim_filter_<variant>.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import precision_recall_f1
from src.detection.claim_filter import RULES, non_claim_rule

RESULTS = ROOT / "evaluation" / "results"
parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="ftbase")
parser.add_argument("--min-supported", type=float, default=0.9)
parser.add_argument("configs", nargs="+")
args = parser.parse_args()


def claims(config, split):
    suffix = "_validation" if split == "validation" else ""
    path = RESULTS / f"suite_{config}_{args.variant}_documents{suffix}_report.json"
    return json.loads(path.read_text())["per_claim"]


rule_stats = {}
val = [r for c in args.configs for r in claims(c, "validation")]
for name, rule in RULES.items():
    hit = [r for r in val if rule(r["claim"])]
    supported = sum(1 - r["y"] for r in hit)
    rule_stats[name] = {"validation_removed": len(hit), "validation_supported": supported,
                        "supported_share": round(supported / len(hit), 4) if hit else None}
kept = [n for n, s in rule_stats.items()
        if s["validation_removed"] and s["supported_share"] >= args.min_supported]
print("rules on validation:", json.dumps(rule_stats, indent=1))
print("kept:", kept)

thr_file = "suite_thresholds_report.json" if args.variant == "ft" else f"suite_{args.variant}_thresholds_report.json"
thresholds = {c: v["threshold_from_validation"]
              for c, v in json.loads((RESULTS / thr_file).read_text())["configs"].items()}


def measure(threshold_of, use_filter):
    per, ys, preds = {}, [], []
    for c in args.configs:
        rows = claims(c, "test")
        y = [r["y"] for r in rows]
        pred = [0 if use_filter and non_claim_rule(r["claim"], kept) else int(r["support"] < threshold_of(c))
                for r in rows]
        per[c] = precision_recall_f1(y, pred)
        ys += y
        preds += pred
    return per, precision_recall_f1(ys, preds)


report = {"variant": args.variant, "min_supported": args.min_supported, "rules": rule_stats,
          "kept_rules": kept, "test": {}}
test_rows = [r for c in args.configs for r in claims(c, "test")]
removed = [r for r in test_rows if non_claim_rule(r["claim"], kept)]
report["test_removed"] = {"claims": len(removed), "hallucinated": sum(r["y"] for r in removed),
                          "of_total": len(test_rows)}
for label, thr in (("per_config_threshold", lambda c: thresholds[c]), ("threshold_0.5", lambda c: 0.5)):
    for use_filter in (False, True):
        per, pooled = measure(thr, use_filter)
        key = f"{label}{'_filtered' if use_filter else ''}"
        report["test"][key] = {"pooled": pooled, "per_config": per}
        print(f"{key:36s} P {pooled['precision']:.4f} R {pooled['recall']:.4f} "
              f"F1 {pooled['f1']:.4f} Acc {pooled['accuracy']:.4f}")
print("test removed:", report["test_removed"])
(RESULTS / f"non_claim_filter_{args.variant}.json").write_text(json.dumps(report, indent=2))
