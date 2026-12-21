"""Response-level comparison with the scorers RAGBench ships (RAGAS, TruLens, GPT-3.5).

    python evaluation/compare_published_scorers.py expertqa techqa covidqa hotpotqa msmarco emanual

RAGBench stores, for every test response, ragas_faithfulness, trulens_groundedness and
gpt3_adherence alongside its label adherence_score (true = every sentence supported).
Those scorers rate whole responses, so TrustRAG is compared at the same level: a
response's hallucination score is 1 - (lowest sentence support), i.e. it is as risky as
its least-supported sentence. Higher score = more likely to contain a hallucination.

AUROC is threshold-free, so no tuning is involved. Each comparison uses only responses
for which every compared scorer has a value. Writes
evaluation/results/published_scorer_comparison.json.
"""
import json
import math
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import auroc

RESULTS = ROOT / "evaluation" / "results"
BENCH = ROOT / "evaluation" / "benchmarks" / "ragbench"
PUBLISHED = ("ragas_faithfulness", "trulens_groundedness", "gpt3_adherence")
OURS = {
    "TrustRAG deployed (retrieved context)": "suite_{c}_base_retrieved_report.json",
    "TrustRAG adapted (fine-tuned, own documents)": "suite_{c}_ftbase_documents_report.json",
}

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
from datasets import load_dataset


def value(x):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


def dataset_rows(config, items):
    """The dataset row behind each benchmark item, matched in order (ids can repeat)."""
    ds = load_dataset("rungalileo/ragbench", config, split="test")
    out, j = [], 0
    for item in items:
        while not (ds[j]["id"] == item["ragbench_id"] and ds[j]["question"] == item["question"]
                   and [t for _, t in ds[j]["response_sentences"]] == [c["text"] for c in item["claims"]]):
            j += 1
        out.append(ds[j])
        j += 1
    return out


def response_scores(items, rows, support):
    """1 - lowest sentence support, per item; checks the rows align with the items."""
    out, i = [], 0
    for item in items:
        n = len(item["claims"])
        if rows is not None and [r["claim"] for r in rows[i:i + n]] != [c["text"] for c in item["claims"]]:
            raise SystemExit("report rows do not align with test_set.json")
        out.append(1 - min(support[i:i + n]))
        i += n
    return out


report = {"configs": {}, "pooled": {}}
pooled = {}
for config in sys.argv[1:]:
    items = json.loads((BENCH / f"{config}_test" / "test_set.json").read_text())
    rows = dataset_rows(config, items)
    systems = {}
    for name, f in OURS.items():
        per_claim = json.loads((RESULTS / f.format(c=config)).read_text())["per_claim"]
        systems[name] = dict(enumerate(response_scores(items, per_claim, [r["support"] for r in per_claim])))
    mc_path = RESULTS / f"minicheck_{config}_test.json"
    if mc_path.exists():
        mc = json.loads(mc_path.read_text())
        systems["MiniCheck-DeBERTa-v3-Large (zero-shot)"] = dict(enumerate(response_scores(items, None, mc["support"])))
    ids = list(range(len(items)))
    for col in PUBLISHED:
        systems[col] = {i: (1 - value(rows[i][col])) if value(rows[i][col]) is not None else None for i in ids}
    common = [i for i in ids if all(s.get(i) is not None for s in systems.values())]
    y = [int(not bool(rows[i]["adherence_score"])) for i in common]
    entry = {"responses": len(common), "with_hallucination": sum(y), "of_total": len(ids),
             "auroc": {name: round(auroc(y, [s[i] for i in common]), 4) for name, s in systems.items()}}
    report["configs"][config] = entry
    for name, s in systems.items():
        pooled.setdefault(name, ([], []))
    pooled.setdefault("_y", ([], []))
    for name, s in systems.items():
        pooled[name][0].extend(s[i] for i in common)
    pooled["_y"][0].extend(y)
    print(config, json.dumps(entry))

y = pooled.pop("_y")[0]
report["pooled"] = {"responses": len(y), "with_hallucination": sum(y),
                    "auroc": {name: round(auroc(y, s), 4) for name, (s, _) in pooled.items()
                              if len(s) == len(y)}}
print("pooled", json.dumps(report["pooled"], indent=1))
(RESULTS / "published_scorer_comparison.json").write_text(json.dumps(report, indent=2))
