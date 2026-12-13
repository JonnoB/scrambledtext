# Training an OCR corrector

`scrambledtext` was built to make training data for language models that correct OCR
errors. The [`examples/ocr_correction`](https://github.com/JonnoB/scrambledtext/tree/main/examples/ocr_correction)
folder does the whole job in three scripts, with the Hugging Face libraries:

1. **`make_dataset.py`** streams clean text from the Hugging Face Hub and corrupts it with
   `scrambledtext`.
2. **`train.py`** fine-tunes a small instruct model on the pairs, with LoRA and TRL's
   `SFTTrainer`.
3. **`evaluate_corrector.py`** measures how much the model reduces the CER and WER of real
   OCR output.

It follows the approach of the [paper](citation.md), simplified and updated: a chat
template instead of a hand-made prompt format, a small default model, and the current
Hugging Face libraries. It is a demonstration, not a tuned recipe.

## Setup

The scripts need a GPU to train in reasonable time: a single 24 GB GPU is enough for the
default model.

```bash
git clone https://github.com/JonnoB/scrambledtext
cd scrambledtext/examples/ocr_correction
python -m pip install -r requirements.txt
```

To run every step at once, use `run.sh`. It makes the data, then for each model trains a
corrector and scores both the base and the fine-tuned model, writing the scores to
`results/`:

```bash
./run.sh            # Qwen2.5-1.5B only
./run.sh 1.5B 7B    # the size comparison in the results below
```

A size is short for `Qwen/Qwen2.5-<size>-Instruct`; any other chat model on the Hub can be
given by its full name. The sections below run the steps one at a time.

## 1. Make the training data

```bash
python make_dataset.py --out ocr_dataset
```

The clean text comes from [Project Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg),
streamed from the Hub, so there is nothing to download first and no licence to worry
about: the books are in the public domain. The script removes the Gutenberg licence header
and footer and the transcribers' notes, joins each paragraph's lines, and groups whole
paragraphs into examples of about 150 words (`--words`). Pass `--source wikipedia` for
modern text from [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)
instead.

Each example is corrupted at its own CER, drawn between 1% and 10% (`--cer`), with a WER of
2.5 to 4.5 times the CER: in the [real OCR](#the-test-set-real-ocr) below, the WER is about
four times the CER. A CER of 5 to 10% is already heavy noise; much more, and the model
learns less. One example in ten (`--clean-share`) is left clean, so the model also learns
to leave correct text alone.

Documents are not shared between the train, validation and test splits. The defaults make
10,000 training examples; the dataset is saved with `save_to_disk`, with the columns `text`
(clean), `ocr` (corrupted), `wer` and `cer` (as measured).

To mimic a particular OCR engine, [learn your own tables](learning-tables.md) and load them
in `make_dataset.py` instead of the bundled ones.

## 2. Train

```bash
python train.py --data ocr_dataset --out ocr_corrector
```

Each example becomes a conversation: the user message asks for the OCR text to be
corrected (the prompt is in `common.py`, shared with the evaluation), and the assistant
reply is the clean text. Only the reply counts towards the loss.

The default model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
trained with LoRA (rank 16 on every linear layer) for one epoch; a 24 GB GPU is enough. The
results below also use [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
from the same family, which needs a 48 GB GPU with a smaller batch:

```bash
python train.py --model Qwen/Qwen2.5-7B-Instruct --data ocr_dataset --out ocr_corrector_7b \
    --batch-size 2 --grad-accum 8
```

Any chat model on the Hub works with `--model`. The paper used Llama 3.1 8B.

## 3. Evaluate

```bash
python evaluate_corrector.py --label "base model" --out base.json
python evaluate_corrector.py --adapter ocr_corrector --label "fine-tuned" --out tuned.json
```

This corrects real OCR output (below) with the model and prints the CER and WER before and
after correction, and the error reduction: the share of errors the model removed. Leave
out `--adapter` to score the base model, as a baseline. The scores, overall and for every
text box, are saved to `--out`, and the corrected texts to a `_corrections.jsonl` file next
to it, to read through. Pass `--data ocr_dataset` to score the synthetic test split
instead, which shows only that the model can undo `scrambledtext`'s noise.

### The test set: real OCR

The test set is bundled with `scrambledtext`, as
[`load_example_ocr`][scrambledtext.load_example_ocr]: 358 text boxes cropped from pages of
19th-century periodicals in the Nineteenth-Century Serials Edition (NCSE), with their human
transcriptions from NCSE v2 (CC BY 4.0; Bourne,
[2026](https://doi.org/10.1093/llc/fqaf151), see [citation](citation.md#the-example-ocr)), and the OCR of the
same crops by Tesseract. Both keep their line breaks. The OCR was made by
`scripts/build_example_ocr.py`.

--8<-- "generated/example_ocr.md"

![CER of each text box of the example OCR](images/generated/example_ocr_cer.png#only-light)
![CER of each text box of the example OCR](images/generated/example_ocr_cer-dark.png#only-dark)

Every box is kept, the unreadable adverts included. They show the basic limit of post-OCR
correction: when the OCR has lost the text, there is nothing left to correct, and only
the image can recover it.

Each box is corrected whole, however long it is. The longest are about 4,600 characters,
much longer than the 150-word training examples, and the model may do worse on them;
splitting long boxes would be fairer to the model, but this is the text as it comes.

### Results

--8<-- "generated/corrector_results.md"

## Going further

- **Faster training.** [Unsloth](https://github.com/unslothai/unsloth) trains LoRA models
  faster and with less memory on one NVIDIA GPU, and works with TRL's `SFTTrainer`. The
  paper's code used it.
- **More data.** Raise `--train` for more training examples.
- **Closer text.** Clean text closer to the documents you want to correct, in period and
  genre, is a natural next step.
