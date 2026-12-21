"""Side-by-side comparison of run_review2_eval.py reports on the same claims.

    python evaluation/compare_reports.py review3_corrected_nli review4_baseline_rerun review4_nli_large
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

rows = []
for prefix in sys.argv[1:]:
    r = json.loads((RESULTS / f"{prefix}_report.json").read_text())
    m, o, nli = r["meta"], r["overall"], r["ablation"]["NLI only"]
    rows.append(
        f"| {prefix} | {Path(m.get('nli_model', '?')).name} | {m.get('window_top_n')} | "
        f"{o['precision']} | {o['recall']} | {o['f1']} | {o['accuracy']} | {o['auroc']} | "
        f"{o['tp']}/{o['fp']}/{o['fn']}/{o['tn']} | {o['best_f1']} ({o['best_f1_thr']}) | "
        f"{nli['f1']} | {nli['auroc']} | {m.get('nli_device', '-')} | {m.get('nli_window_ms_per_claim', '-')} |"
    )
print("| Report | NLI model | windows | P | R | F1 | Acc | AUC | TP/FP/FN/TN | best-F1 (thr) "
      "| NLI-only F1 | NLI-only AUC | device | NLI ms/claim |")
print("|---" * 14 + "|")
print("\n".join(rows))
