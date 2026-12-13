#!/usr/bin/env bash
# Run the whole example: make the data, then for each model train a corrector and score
# the base and fine-tuned model on the bundled real OCR.
#
#   ./run.sh                 # Qwen2.5-1.5B only (a 24 GB GPU is enough)
#   ./run.sh 1.5B 7B         # the size comparison in the docs (7B needs a 48 GB GPU)
#   ./run.sh Qwen/Qwen2.5-3B-Instruct    # any chat model on the Hub, by its full name
#
# A Qwen2.5 size is short for Qwen/Qwen2.5-<size>-Instruct. Models of 7B and up train with
# a smaller batch (2, with 8 accumulation steps: the same effective batch of 16). Extra
# arguments for each step can be passed in DATA_ARGS, TRAIN_ARGS and EVAL_ARGS, e.g.
# TRAIN_ARGS="--max-steps 50" or EVAL_ARGS="--n 50".
# The dataset is made once and reused: delete ocr_dataset/ to make it again, for example
# after a quick test with a small DATA_ARGS. Results go to results/.
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -eq 0 ]; then
  set -- 1.5B
fi

if [ ! -d ocr_dataset ]; then
  python make_dataset.py --out ocr_dataset ${DATA_ARGS:-}
fi
mkdir -p results

for model in "$@"; do
  if [[ "$model" != */* ]]; then
    model="Qwen/Qwen2.5-${model}-Instruct"
  fi
  name="$(basename "$model")"
  batch=""
  # Models of 7B parameters and up: a smaller batch, so that they fit in 48 GB
  size="$(grep -oE '[0-9.]+B' <<< "$name" | head -1 | tr -d B || true)"  # empty if no size
  if [ -n "$size" ] && awk "BEGIN {exit !($size >= 7)}"; then
    batch="--batch-size 2 --grad-accum 8"
  fi

  echo "=== $name"
  python train.py --model "$model" --data ocr_dataset --out "correctors/$name" $batch ${TRAIN_ARGS:-}
  python evaluate_corrector.py --model "$model" --label "$name base" --out "results/${name}_base.json" ${EVAL_ARGS:-}
  python evaluate_corrector.py --model "$model" --adapter "correctors/$name" \
    --label "$name fine-tuned" --out "results/${name}_tuned.json" ${EVAL_ARGS:-}
done

echo "Scores are in results/. For the docs, copy the .json files (not the _corrections.jsonl"
echo "files) into docs/data/corrector_results/."
