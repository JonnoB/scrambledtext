# Training an OCR corrector with scrambledtext

Fine-tune a small language model to correct OCR errors, using synthetic training data made
with `scrambledtext`. The full walkthrough is in the documentation:
<https://scrambledtext.the3tc.ai/training-a-corrector/>.

```bash
python -m pip install -r requirements.txt

./run.sh                 # every step, for Qwen2.5-1.5B
./run.sh 1.5B 7B         # both sizes in the docs (7B needs a 48 GB GPU)
TAG=nojunk DATA_ARGS="--junk 0" ./run.sh 1.5B 7B   # the same, trained without junk

# or step by step:

python make_dataset.py --out ocr_dataset                    # Gutenberg text + scrambledtext noise and junk
python train.py --data ocr_dataset --out ocr_corrector      # LoRA fine-tune (needs a GPU)
python evaluate_corrector.py --label "base model" --out base.json                       # baseline
python evaluate_corrector.py --adapter ocr_corrector --label "fine-tuned" --out tuned.json
```

| File | What it does |
|---|---|
| `make_dataset.py` | Streams clean text from the Hugging Face Hub (Project Gutenberg or Wikipedia), corrupts it line by line at a CER between 1% and 10%, adds junk (`--junk`, 0 for none), joins the lines into paragraphs, and saves train, validation and test splits. |
| `train.py` | Fine-tunes an instruct model (default `Qwen/Qwen2.5-1.5B-Instruct`) with rank-stabilised LoRA and TRL's `SFTTrainer`, with the paper's settings. |
| `evaluate_corrector.py` | Corrects real Tesseract OCR of 19th-century periodicals, bundled with scrambledtext (`load_example_ocr`), and reports the median CER and WER before and after, as typed and normalised. |
| `common.py` | The prompt and the text layouts, shared by training and evaluation, and the normalisation used in scoring. |
| `run.sh` | Runs every step for one or more models; `DATA_ARGS`, `TRAIN_ARGS` and `EVAL_ARGS` pass extra arguments, and `TAG` names a variant. |

For a quick check that everything runs, on a CPU, use a tiny model, a few steps and a few
texts:

```bash
DATA_ARGS="--train 32 --validation 4 --test 4" TRAIN_ARGS="--max-steps 2 --batch-size 2" \
EVAL_ARGS="--n 3" ./run.sh HuggingFaceTB/SmolLM2-135M-Instruct
rm -rf ocr_dataset* correctors results   # before a real run, which would reuse the tiny dataset
```
