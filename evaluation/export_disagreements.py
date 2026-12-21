"""List every claim whose tri-state prediction disagrees with its hand label.

    python evaluation/export_disagreements.py --report review3_corrected_nli \
        --compare review4_nli_large_mnli

A supported claim agrees only when predicted SUPPORTED; a hallucinated claim only when
predicted HALLUCINATED. Error types:
  false_alarm       label supported,    predicted HALLUCINATED (a binary false positive)
  missed            label hallucinated, predicted SUPPORTED or WEAKLY_SUPPORTED (binary false negative)
  weak_on_supported label supported,    predicted WEAKLY_SUPPORTED (correct for the binary metric)
Writes evaluation/results/<report>_disagreements.csv and .md.
"""
import argparse
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
parser = argparse.ArgumentParser()
parser.add_argument("--report", default="review3_corrected_nli")
parser.add_argument("--compare", help="Another report on the same claims whose prediction is shown alongside.")
args = parser.parse_args()

rows = json.loads((RESULTS / f"{args.report}_report.json").read_text())["per_claim"]
other = None
if args.compare:
    other = {(r["q"], r["claim"]): r for r in
             json.loads((RESULTS / f"{args.compare}_report.json").read_text())["per_claim"]}


def error_type(r):
    if r["y"] == 1:
        return None if r["cls"] == "HALLUCINATED" else "missed"
    return {"SUPPORTED": None, "HALLUCINATED": "false_alarm", "WEAKLY_SUPPORTED": "weak_on_supported"}[r["cls"]]


out = []
for n, r in enumerate(rows, 1):
    kind = error_type(r)
    if kind is None:
        continue
    row = {"claim_no": n, "error_type": kind, "question": r["q"], "claim": r["claim"],
           "label": "HALLUCINATED" if r["y"] else "SUPPORTED", "predicted": r["cls"],
           "support": round(r["support"], 4), "nli": round(r["nli"], 4),
           "bertscore": round(r["bert"], 4), "cosine": round(r["cos"], 4)}
    if other is not None:
        o = other[(r["q"], r["claim"])]
        row[f"predicted_{args.compare}"] = o["cls"]
        row[f"support_{args.compare}"] = round(o["support"], 4)
    row["your_verdict"] = ""
    out.append(row)

order = {"false_alarm": 0, "missed": 1, "weak_on_supported": 2}
out.sort(key=lambda r: (order[r["error_type"]], r["claim_no"]))
base = RESULTS / f"{args.report}_disagreements"
with open(f"{base}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)

cols = [c for c in out[0] if c != "your_verdict"]
md = [f"# Claims where `{args.report}` disagrees with the hand label\n",
      f"{len(out)} of {len(rows)} claims. Weights 0.45/0.35/0.20; SUPPORTED >= 0.75 > WEAKLY_SUPPORTED >= 0.50 > HALLUCINATED.\n",
      "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for r in out:
    md.append("| " + " | ".join(str(r[c]).replace("|", "\\|") for c in cols) + " |")
Path(f"{base}.md").write_text("\n".join(md) + "\n")
counts = {k: sum(r["error_type"] == k for r in out) for k in order}
print(f"{len(out)} disagreements {counts} -> {base}.csv / .md")
if other is not None:
    fixed = sum(1 for r in out if r["error_type"] != "weak_on_supported" and
                (r[f"predicted_{args.compare}"] == "HALLUCINATED") == (r["label"] == "HALLUCINATED"))
    print(f"binary errors corrected by {args.compare}: {fixed} of {counts['false_alarm'] + counts['missed']}")
