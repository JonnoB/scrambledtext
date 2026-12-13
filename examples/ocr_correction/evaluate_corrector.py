"""
Measure how much a corrector reduces OCR errors on real OCR output.

Corrects each OCR text with the model, then reports the character and word error rates
(CER, WER) against the ground truth before and after correction, and the error reduction:
the share of errors removed. Texts are compared with runs of whitespace collapsed.

By default the test set is scrambledtext's bundled example of real OCR
(`load_example_ocr`): Tesseract output for 358 text boxes from 19th-century periodicals,
with their human transcriptions. Each box is corrected whole, however long it is. Pass
--data to test on the synthetic test split made by make_dataset.py instead.

The scores, overall and for every text, are saved to --out (JSON), small enough to keep;
the docs plot them from docs/data/corrector_results/. The corrected texts go next to it,
in a _corrections.jsonl file.

    python evaluate_corrector.py --label "Qwen2.5-1.5B base" --out base.json
    python evaluate_corrector.py --adapter ocr_corrector --label "Qwen2.5-1.5B fine-tuned" --out tuned.json
"""
from __future__ import annotations

import argparse
import json

import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import prompt_messages
from scrambledtext import character_error_rate, load_example_ocr, word_error_rate


def load_model(base, adapter):
    tokenizer = AutoTokenizer.from_pretrained(adapter or base)
    tokenizer.padding_side = "left"  # generation continues from the right
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(base, dtype="auto").to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tokenizer, model.eval()


@torch.no_grad()
def correct(texts, tokenizer, model, batch_size):
    """Correct `texts`, in batches of similar length so that little is padding."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    corrected = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                prompt_messages(texts[i]), add_generation_prompt=True, tokenize=False
            )
            for i in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        longest = max(len(tokenizer(texts[i])["input_ids"]) for i in batch)
        output = model.generate(
            **inputs,
            max_new_tokens=int(longest * 1.5) + 20,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        for i, text in zip(batch, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
            corrected[i] = text.strip()
        print(f"\rCorrected {start + len(batch)} of {len(texts)}", end="", flush=True)
    print()
    return corrected


def flat(text):
    return " ".join(text.split())


def overall(rows, key):
    """A rate over the whole set: total edits divided by total length."""
    unit = "chars" if key.startswith("cer") else "words"
    return sum(r[key] * r[unit] for r in rows) / sum(r[unit] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="the base model")
    parser.add_argument("--adapter", help="the LoRA adapter saved by train.py; omit for the base model")
    parser.add_argument("--data", help="test on this make_dataset.py dataset's test split instead")
    parser.add_argument("--n", type=int, default=None, help="evaluate only the first N texts")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--label", help="a name for this run, used in plots")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    if args.data:
        test = load_from_disk(args.data)["test"]
        examples = [{"id": str(i), "ground_truth": r["text"], "ocr": r["ocr"]} for i, r in enumerate(test)]
    else:
        examples = load_example_ocr()
    examples = examples[: args.n]

    tokenizer, model = load_model(args.model, args.adapter)
    corrected = correct([e["ocr"] for e in examples], tokenizer, model, args.batch_size)

    rows = []
    for example, fixed in zip(examples, corrected):
        truth, ocr = flat(example["ground_truth"]), flat(example["ocr"])
        rows.append({
            "id": example["id"],
            "chars": len(truth),
            "words": len(truth.split()),
            "cer_before": character_error_rate(truth, ocr),
            "cer_after": character_error_rate(truth, flat(fixed)),
            "wer_before": word_error_rate(truth, ocr),
            "wer_after": word_error_rate(truth, flat(fixed)),
        })

    summary = {key: overall(rows, key) for key in ("cer_before", "cer_after", "wer_before", "wer_after")}
    for rate in ("cer", "wer"):
        before, after = summary[f"{rate}_before"], summary[f"{rate}_after"]
        summary[f"{rate}_reduction"] = 1 - after / before if before else 0.0
        print(f"{rate.upper()} {before:.4f} -> {after:.4f}  error reduction {summary[f'{rate}_reduction']:.1%}")

    result = {
        "label": args.label or (args.adapter or args.model),
        "model": args.model,
        "adapter": args.adapter,
        "test_set": args.data or "load_example_ocr",
        "summary": summary,
        "rows": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    corrections = args.out.rsplit(".", 1)[0] + "_corrections.jsonl"
    with open(corrections, "w", encoding="utf-8") as f:
        for example, fixed in zip(examples, corrected):
            record = {"id": example["id"], "ground_truth": example["ground_truth"],
                      "ocr": example["ocr"], "corrected": fixed}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(rows)} texts; wrote the scores to {args.out} and the texts to {corrections}")


if __name__ == "__main__":
    main()
