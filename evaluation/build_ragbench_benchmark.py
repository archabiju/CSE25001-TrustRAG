"""Convert one RAGBench config into TrustRAG's test-set format.

    python evaluation/build_ragbench_benchmark.py --config expertqa --split test --sample 100

RAGBench (rungalileo/ragbench, CC BY 4.0) ships LLM-annotated responses. This
script never invents or relabels examples:

* claims        = the response sentences RAGBench already split (response_sentences)
* hallucinated  = the sentence key is listed in unsupported_response_sentence_keys
* corpus        = every document of the selected examples, one .txt file per unique
                  document (named by content hash, so duplicates collapse)
* relevant docs = documents whose sentence keys appear in all_relevant_sentence_keys
* documents     = every document the response was generated from (for --context documents)

The per-sentence fully_supported flag is not used as the label: in the configs
annotated by gpt-4-turbo it is null, while unsupported_response_sentence_keys is
populated for every config and agrees with the response-level adherence_score.

An example is dropped, never repaired, when its labels cannot be attached to its
sentences exactly (see the drop counts in manifest.json).

Writes <out-dir>/test_set.json, <out-dir>/corpus/*.txt and <out-dir>/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rungalileo/ragbench"
DOC_KEY_RE = re.compile(r"^(\d+)")


def load_split(config: str, split: str):
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    if platform.system() == "Darwin":
        sys.path.insert(0, str(ROOT / "scripts"))
        from download_models import build_macos_bundle, patch_ssl

        patch_ssl(build_macos_bundle())
    from datasets import load_dataset

    return load_dataset(DATASET, config, split=split)


def doc_name(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] + ".txt"


def convert(example: dict) -> tuple[dict | None, str | None]:
    """Return (test-set item, None) or (None, reason the example was dropped)."""
    sentences = example["response_sentences"]
    documents = example["documents"]
    if not sentences:
        return None, "no_response_sentences"
    if not documents:
        return None, "no_documents"

    keys = [key for key, _ in sentences]
    if len(set(keys)) != len(keys):
        return None, "duplicate_response_sentence_keys"
    unsupported = example["unsupported_response_sentence_keys"]
    if any(key not in keys for key in unsupported):
        return None, "unsupported_key_not_in_response"
    if bool(example["adherence_score"]) != (len(unsupported) == 0):
        return None, "adherence_disagrees_with_unsupported_keys"

    relevant = set()
    for key in example["all_relevant_sentence_keys"]:
        match = DOC_KEY_RE.match(key)
        if match is None or int(match.group(1)) >= len(documents):
            return None, "relevant_key_unparseable_or_out_of_range"
        relevant.add(int(match.group(1)))

    unsupported = set(unsupported)
    return {
        "question": example["question"],
        "relevant_sources": [doc_name(documents[i]) for i in sorted(relevant)],
        "documents": [doc_name(d) for d in documents],
        "claims": [
            {"text": text, "hallucinated": key in unsupported}
            for key, text in sentences
        ],
        "ragbench_id": example["id"],
    }, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="expertqa")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--sample", type=int, help="Keep N usable examples (seeded shuffle).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    name = f"{args.config}_{args.split}" + (f"_sample{args.sample}" if args.sample else "")
    out = args.out_dir or ROOT / "evaluation" / "benchmarks" / "ragbench" / name

    ds = load_split(args.config, args.split)
    rows = ds.shuffle(seed=args.seed) if args.sample else ds

    items, docs, dropped = [], {}, Counter()
    annotators, generators = Counter(), Counter()
    for example in rows:
        item, reason = convert(example)
        if item is None:
            dropped[reason] += 1
            continue
        items.append(item)
        annotators[example["annotating_model_name"]] += 1
        generators[example["generation_model_name"]] += 1
        for text in example["documents"]:
            docs[doc_name(text)] = text
        if args.sample and len(items) == args.sample:
            break
    if args.sample and len(items) < args.sample:
        raise SystemExit(f"Only {len(items)} usable examples; asked for {args.sample}.")

    for generated in ("corpus", "index"):
        shutil.rmtree(out / generated, ignore_errors=True)
    (out / "corpus").mkdir(parents=True)
    for file_name, text in docs.items():
        (out / "corpus" / file_name).write_text(text, encoding="utf-8")
    (out / "test_set.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))

    claims = [c for item in items for c in item["claims"]]
    hallucinated = sum(c["hallucinated"] for c in claims)
    manifest = {
        "dataset": DATASET,
        "license": "CC BY 4.0",
        "config": args.config,
        "split": args.split,
        "split_rows": len(ds),
        "sample": args.sample,
        "seed": args.seed if args.sample else None,
        "fields": list(ds.features),
        "label_rule": "hallucinated = response sentence key is in unsupported_response_sentence_keys",
        "label_is_binary": True,
        "threshold": None,
        "labels_are_llm_annotations": True,
        "annotating_models": dict(annotators),
        "generation_models": dict(generators),
        "relevant_sources_rule": "documents whose index prefixes a key in all_relevant_sentence_keys",
        "questions_without_relevant_sources": sum(not i["relevant_sources"] for i in items),
        "dropped_examples": dict(dropped),
        "counts": {
            "questions": len(items),
            "claims": len(claims),
            "hallucinated_claims": hallucinated,
            "supported_claims": len(claims) - hallucinated,
            "corpus_documents": len(docs),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
