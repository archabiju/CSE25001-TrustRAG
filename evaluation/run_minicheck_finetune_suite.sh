#!/usr/bin/env bash
# Fine-tune MiniCheck-large on RAGBench train, score validation/test with it, and fuse with TrustRAG.
# Usage: caffeinate -dis bash evaluation/run_minicheck_finetune_suite.sh [PID_TO_WAIT_FOR]
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl
CONFIGS="expertqa covidqa hotpotqa msmarco techqa emanual"
MODEL=models/finetuned/minicheck-deberta-v3-large-ragbench
PY=.venv/bin/python

if [ -n "${1:-}" ]; then
  echo "waiting for pid $1"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

[ -f "$MODEL/model.safetensors" ] || $PY evaluation/finetune_minicheck_ragbench.py \
  --config $CONFIGS --max-examples-per-config 500 --epochs 2

for split in validation test; do
  todo=""
  for c in $CONFIGS; do
    [ -f "evaluation/results/minicheck_ft_${c}_${split}.json" ] || todo="$todo $c"
  done
  [ -z "$todo" ] || $PY evaluation/minicheck_scores.py --model "$MODEL" --out-prefix minicheck_ft --split "$split" $todo
done

$PY evaluation/minicheck_fusion.py --variant ftbase $CONFIGS
$PY evaluation/minicheck_fusion.py --variant ftbase --minicheck-prefix minicheck_ft $CONFIGS
echo "suite done"
