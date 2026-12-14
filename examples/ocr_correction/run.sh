#!/usr/bin/env bash
# Run the whole example: make the data, then for each model and layout train a corrector
# and score the base and fine-tuned model on the bundled real OCR.
#
#   ./run.sh                 # Qwen2.5-1.5B only (a 24 GB GPU is enough)
#   ./run.sh 1.5B 7B         # the size comparison in the docs (7B needs a 48 GB GPU)
#   ./run.sh Qwen/Qwen2.5-3B-Instruct    # any chat model on the Hub, by its full name
#   LAYOUTS="paragraphs lines" ./run.sh 1.5B 7B   # also compare text layouts
#
# A Qwen2.5 size is short for Qwen/Qwen2.5-<size>-Instruct. Models of 7B and up train with
# a smaller batch (2, with 8 accumulation steps: the same effective batch of 16).
# LAYOUTS is "paragraphs" by default: the OCR's lines are joined before correction. "lines"
# keeps them, and trains on text wrapped into short column lines.
# Extra arguments for each step can be passed in DATA_ARGS, TRAIN_ARGS and EVAL_ARGS, e.g.
# TRAIN_ARGS="--max-steps 50" or EVAL_ARGS="--n 50".
# TAG names a variant, so that its dataset, model and results sit beside the default ones:
#   TAG=nojunk DATA_ARGS="--junk 0" ./run.sh 1.5B 7B   # train without junk, to compare
# Each dataset is made once and reused: delete ocr_dataset_<layout>/ to make it again, for
# example after a quick test with a small DATA_ARGS. Results go to results/.
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -eq 0 ]; then
  set -- 1.5B
fi
layouts="${LAYOUTS:-paragraphs}"
tag="${TAG:+_$TAG}"  # "_nojunk" for TAG=nojunk, nothing without a TAG

for layout in $layouts; do
  if [ ! -d "ocr_dataset_$layout$tag" ]; then
    python make_dataset.py --layout "$layout" --out "ocr_dataset_$layout$tag" ${DATA_ARGS:-}
  fi
done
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

  for layout in $layouts; do
    run="${name}_${layout}${tag}"
    echo "=== $run"
    python train.py --model "$model" --data "ocr_dataset_$layout$tag" --out "correctors/$run" $batch ${TRAIN_ARGS:-}
    base="results/${name}_${layout}_base.json"
    if [ ! -f "$base" ]; then  # the base model is scored once, whatever the TAG
      python evaluate_corrector.py --model "$model" --layout "$layout" \
        --label "$name base, $layout" --out "$base" ${EVAL_ARGS:-}
    fi
    python evaluate_corrector.py --model "$model" --adapter "correctors/$run" --layout "$layout" \
      --label "$name fine-tuned, $layout${TAG:+, $TAG}" --out "results/${run}_tuned.json" ${EVAL_ARGS:-}
  done
done

echo "Scores are in results/. For the docs, run (from the repository root):"
echo "  python docs/scripts/collect_results.py examples/ocr_correction/results"
