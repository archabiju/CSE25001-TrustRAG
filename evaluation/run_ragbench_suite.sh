#!/usr/bin/env bash
# Evaluate TrustRAG on several RAGBench configs.
#
#   bash evaluation/run_ragbench_suite.sh
#   NLI_BASE=cross-encoder/nli-deberta-v3-base VARIANT=ftbase bash evaluation/run_ragbench_suite.sh
#
# Needs the benchmarks from build_ragbench_benchmark.py (test and validation splits).
# 1. shipped pipeline (retrieved context, base NLI) on each test split
# 2. fine-tune one NLI model on the combined train splits
# 3. fine-tuned NLI with own-document context on each validation and test split
# 4. per-config threshold chosen on validation, applied to test
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CONFIGS=(expertqa covidqa hotpotqa msmarco techqa emanual)
NLI_BASE=${NLI_BASE:-cross-encoder/nli-deberta-v3-small}
VARIANT=${VARIANT:-ft}
MODEL=models/finetuned/${NLI_BASE##*/}-ragbench-6configs
PY=.venv/bin/python

evaluate() {  # config, split, output prefix, title, extra args...
  local config=$1 split=$2 prefix=$3 title=$4; shift 4
  local b=evaluation/benchmarks/ragbench/${config}_${split}
  if [[ -f evaluation/results/${prefix}_report.json ]]; then
    echo "skip $prefix (report exists)"; return
  fi
  $PY evaluation/run_review2_eval.py --test-set "$b/test_set.json" --corpus-dir "$b/corpus" \
    --index-dir "$b/index" --output-prefix "$prefix" --title "$title" "$@" \
    > "evaluation/results/logs/${prefix}.log" 2>&1
  echo "done $prefix"
}

mkdir -p evaluation/results/logs
for c in "${CONFIGS[@]}"; do
  evaluate "$c" test "suite_${c}_base_retrieved" "RAGBench $c test, shipped pipeline (retrieved context, base NLI)"
done

if [[ ! -f $MODEL/model.safetensors ]]; then
  $PY evaluation/finetune_nli_ragbench.py --config "${CONFIGS[@]}" --base-model "$NLI_BASE" \
    --max-examples-per-config 800 --epochs 2 > "evaluation/results/logs/finetune_${VARIANT}_6configs.log" 2>&1
  echo "done fine-tuning"
fi

for split in test validation; do
  for c in "${CONFIGS[@]}"; do
    suffix=$([[ $split == test ]] && echo "" || echo "_validation")
    evaluate "$c" "$split" "suite_${c}_${VARIANT}_documents${suffix}" \
      "RAGBench $c $split, ${NLI_BASE##*/} fine-tuned on 6 configs, own-document context" \
      --context documents --nli-model "$MODEL"
  done
done

$PY evaluation/threshold_per_config.py --variant "$VARIANT" "${CONFIGS[@]}"
echo SUITE_DONE
