#!/usr/bin/env bash
# Score the six RAGBench subsets (test and validation, own-document context) with a
# zero-shot large NLI checkpoint, then fit per-config thresholds and the MiniCheck fusion
# on validation and score test once.
#
#   caffeinate -is bash evaluation/run_ragbench_large_nli.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl LOKY_MAX_CPU_COUNT=8
MODEL=${MODEL:-models/nli/MoritzLaurer_DeBERTa-v3-large-mnli-fever-anli-ling-wanli}
VARIANT=${VARIANT:-mnlil}
CONFIGS=(expertqa covidqa hotpotqa msmarco techqa emanual)
PY=.venv/bin/python
mkdir -p evaluation/results/logs

for c in "${CONFIGS[@]}"; do
  for split in test validation; do
    suffix=$([[ $split == test ]] && echo "" || echo "_validation")
    prefix=suite_${c}_${VARIANT}_documents${suffix}
    b=evaluation/benchmarks/ragbench/${c}_${split}
    if [[ -f evaluation/results/${prefix}_report.json ]]; then echo "skip $prefix"; continue; fi
    start=$(date +%s)
    if $PY evaluation/run_review2_eval.py --test-set "$b/test_set.json" --corpus-dir "$b/corpus" \
        --index-dir "$b/index" --output-prefix "$prefix" --context documents --nli-model "$MODEL" \
        --title "RAGBench $c $split, ${MODEL##*/} (zero-shot), own-document context" \
        > "evaluation/results/logs/${prefix}.log" 2>&1; then
      echo "done $prefix ($(( $(date +%s) - start ))s)"
    else
      echo "FAILED $prefix"
    fi
  done
done

$PY evaluation/threshold_per_config.py --variant "$VARIANT" "${CONFIGS[@]}"
$PY evaluation/minicheck_fusion.py --variant "$VARIANT" "${CONFIGS[@]}"
echo ALL_DONE
