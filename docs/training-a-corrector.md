# Training an OCR corrector

`scrambledtext` was built to make training data for language models that correct OCR
errors. The [`examples/ocr_correction`](https://github.com/THE-3TC/scrambledtext/tree/main/examples/ocr_correction)
folder does the whole job in three scripts, with the Hugging Face libraries:

1. **`make_dataset.py`** streams clean text from the Hugging Face Hub and corrupts it with
   `scrambledtext`.
2. **`train.py`** fine-tunes a small instruct model on the pairs, with LoRA and TRL's
   `SFTTrainer`.
3. **`evaluate_corrector.py`** measures how much the model reduces the CER and WER of real
   OCR output.

It follows the approach of the [paper](https://doi.org/10.1007/s10032-025-00522-0), with the paper's training settings,
simplified and updated: a chat template instead of a hand-made prompt format, small
default models, and the current Hugging Face libraries. It is a demonstration to adapt,
not a tuned recipe.

## Setup

The scripts need a GPU to train in reasonable time: a single 24 GB GPU is enough for the
default model.

```bash
git clone https://github.com/THE-3TC/scrambledtext
cd scrambledtext/examples/ocr_correction
python -m pip install -r requirements.txt
```

To run every step at once, use `run.sh`. It makes the data, then for each model trains a
corrector and scores both the base and the fine-tuned model, writing the scores to
`results/`:

```bash
./run.sh            # Qwen2.5-1.5B only
./run.sh 1.5B 7B    # both model sizes in the results below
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
and footer and the transcribers' notes, and groups paragraphs into examples of about 150
words (`--words`). Pass `--source wikipedia` for modern text from
[English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) instead.

Each example is made to look like a text box cut from a page of OCR:

- **Corrupted line by line.** The text is wrapped into lines the width of a newspaper
  column and corrupted at its own CER, drawn between 1% and 10% (`--cer`), with a WER of
  2.5 to 4.5 times the CER: in the [real OCR](#the-test-set-real-ocr) below, the WER is
  about four times the CER. A CER of 5 to 10% is already heavy noise; much more, and the
  model learns less.
- **Junk added.** OCR often reads specks, rules and borders as runs of stray marks, such as
  `.,;'` or `|||`, mostly at the start or end of a line. The [junk pass](how-it-works.md#junk-a-second-pass)
  adds them. The bundled junk table was learnt from fairly clean newspaper OCR, and the
  Tesseract OCR below has about three times as much, so the default is `--junk 3`;
  `--junk 0` turns it off.
- **Joined into paragraphs.** The lines are then joined back into paragraphs, rejoining
  words hyphenated at a line end, which is how the OCR is given to the model too. The
  model sees whole paragraphs, and the context that comes with them.
- **Sometimes cut mid-sentence.** A text box often starts or ends in the middle of a
  sentence, so a quarter of the examples do too (`--cut-share`). Otherwise the model learns
  that a text always ends in a full stop, and finishes cut-off sentences on its own.

One example in ten (`--clean-share`) is left clean, so the model also learns to leave
correct text alone. Documents are not shared between the train, validation and test
splits. The defaults make 2,000 training examples, which the paper found enough; the
dataset is saved with `save_to_disk`, with the columns `text` (clean), `ocr` (corrupted),
`wer` and `cer` (as measured).

To mimic a particular OCR engine, [learn your own tables](learning-tables.md) and load them
in `make_dataset.py` instead of the bundled ones.

## 2. Train

```bash
python train.py --data ocr_dataset --out ocr_corrector
```

Each example becomes a conversation: the user message asks for the OCR text to be
corrected (the prompt is in `common.py`, shared with the evaluation), and the assistant
reply is the clean text. Only the reply counts towards the loss.

The default model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
It is trained with the paper's settings: rank-stabilised LoRA (rank 64 on every linear
layer), a learning rate of 5e-5, a batch of 16 and one epoch. A 24 GB GPU is enough. The
results below also use [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
from the same family, which fits on a 48 GB GPU with a smaller batch, accumulated to the
same 16:

```bash
python train.py --model Qwen/Qwen2.5-7B-Instruct --data ocr_dataset --out ocr_corrector_7b \
    --batch-size 2 --grad-accum 8
```

`run.sh` does this for models of 7B and up. Any chat model on the Hub works with
`--model`. The paper used Llama 3.1 8B.

Training is quick and cheap. On the 2,000 default examples, the 1.5B model took 2 minutes
to train and cost about $0.10; the 7B model took 6 minutes and cost about $0.28. We used
a rented NVIDIA RTX PRO 6000 at $2.69 an hour.

## 3. Evaluate

```bash
python evaluate_corrector.py --label "base model" --out base.json
python evaluate_corrector.py --adapter ocr_corrector --label "fine-tuned" --out tuned.json
```

This corrects real OCR output (below) with the model and prints the CER and WER before and
after correction. Leave out `--adapter` to score the base model, as a baseline. The scores
for every text box are saved to `--out`, and the corrected texts to a `_corrections.jsonl`
file next to it, to read through. Pass `--data ocr_dataset` to score the synthetic test
split instead, which shows only that the model can undo `scrambledtext`'s noise.

Two choices shape the scores:

- **Medians.** The scores reported are medians over the text boxes. A few boxes go badly
  wrong, for example when the model repeats itself, and their error rates can be far above
  100%; a mean or a total over all the text would be decided by those few boxes.
- **Normalised text.** The text is also scored after normalising it: lower case, one form
  of each quote and dash, a run of one repeated mark (`....`, `----`) counted as one mark,
  no space before punctuation, and spaces collapsed. Whether a transcriber typed a curly or
  a straight quote, or how many dots they put in a row of dots, is not an OCR error, and
  makes no difference to most uses of the text. Both scores are saved; the results below
  use the normalised ones.

### The test set: real OCR

The test set is bundled with `scrambledtext`, as
[`load_example_ocr`][scrambledtext.load_example_ocr]: 358 text boxes cropped from pages of
19th-century periodicals in the Nineteenth-Century Serials Edition (NCSE), with their human
transcriptions from NCSE v2 ([Bourne, 2026](https://doi.org/10.1093/llc/fqaf151)), and the
OCR of the same crops by Tesseract. Both keep their line breaks. The OCR was made by
`scripts/build_example_ocr.py`.

--8<-- "generated/example_ocr.md"

![CER of each text box of the example OCR](images/generated/example_ocr_cer.png#only-light)
![CER of each text box of the example OCR](images/generated/example_ocr_cer-dark.png#only-dark)

These are the CERs of the text as typed; normalised, the median box's CER is 4.7%. Every
box is kept, the unreadable adverts included. They show the basic limit of post-OCR
correction: when the OCR has lost the text, there is nothing left to correct, and only the
image can recover it.

Each box is corrected whole, however long it is. The longest are about 4,600 characters,
much longer than the 150-word training examples, and the model may do worse on them;
splitting long boxes would be fairer to the model, but this is the text as it comes.

### Results

--8<-- "generated/corrector_results.md"

![Median CER of the OCR and of each model](images/generated/corrector_results.png#only-light)
![Median CER of the OCR and of each model](images/generated/corrector_results-dark.png#only-dark)

The median CER over the 358 text boxes, after normalisation, for the OCR and for each
model. The dashed line marks the OCR: bars below it mean the model improved the text.

In the table, the reductions are of the OCR's median, and "Boxes improved" is the share of
text boxes whose CER the model lowered. What the results show:

- **Fine-tuning makes a small model useful.** Asked to correct the OCR without training,
  the 1.5B model makes the text worse. Trained on 2,000 synthetic examples, it cuts the
  WER by half.
- **A larger model is already a fair corrector, and training still helps.** The 7B base
  model improves the text out of the box. Fine-tuned with junk, it cuts the OCR's CER by
  61%, and improves four boxes in five.
- **Junk helps.** Trained with junk, both models do better than trained without it, and
  better on more text boxes: 106 boxes improved and 70 got worse for the 1.5B, 119 and 54
  for the 7B.
- **Lost text stays lost.** Where the OCR lost the text, as on the advert page, no model
  can bring it back. A few corrections still go wrong: the fine-tuned 7B repeats itself on
  4 of the 358 boxes.

### Reproducing the results

The results above come from two runs of `run.sh`, one with junk (the default) and one
without, then two scripts that turn the scores into the table and plot. From the root of
the repository, on a machine with a GPU:

```bash
python -m pip install -r examples/ocr_correction/requirements.txt
python -m pip install ".[docs]"

# We used one RTX PRO 6000 (96 GB), with the 7B model at the default batch size. On a
# 48 GB GPU, leave out this line: run.sh then trains the 7B model with a smaller batch.
export TRAIN_ARGS="--batch-size 8 --grad-accum 2"

examples/ocr_correction/run.sh 1.5B 7B
TAG=nojunk DATA_ARGS="--junk 0" examples/ocr_correction/run.sh 1.5B 7B

python docs/scripts/collect_results.py examples/ocr_correction/results
python docs/scripts/make_figures.py
```

`TAG` names a variant, so that its dataset, models and results sit beside the default
ones. `collect_results.py` writes the scores of each text box to
`docs/data/corrector_results.csv`, and `make_figures.py` makes the table
(`docs/generated/corrector_results.md`) and the plot (`docs/images/generated/`) from it.
The models' outputs vary a little from run to run, so expect scores close to these, not
the same.

## Going further

- **Your own OCR.** [Learn tables](learning-tables.md) from a few hundred lines of your OCR
  and its transcription, and the training noise, junk included, will match your engine
  and documents.
- **Closer text.** Clean text closer to the documents you want to correct, in period and
  genre, is a natural next step.
- **Line by line.** `--layout lines` in `make_dataset.py` and `evaluate_corrector.py`
  keeps the line breaks, for line-level correction. In our tests it did worse than
  paragraphs at both model sizes, with less context to go on.
- **Faster training.** [Unsloth](https://github.com/unslothai/unsloth) trains LoRA models
  faster and with less memory on one NVIDIA GPU, and works with TRL's `SFTTrainer`. The
  paper's code used it.
