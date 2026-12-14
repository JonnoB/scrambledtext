"""
Fine-tune a small instruct model to correct OCR errors, with LoRA and TRL's SFTTrainer.

The model learns to turn the `ocr` column of the dataset made by make_dataset.py into the
`text` column. Only the corrected text (the completion) counts towards the loss. The
result is a LoRA adapter, saved to --out.

    python train.py --data ocr_dataset --out ocr_corrector
    python train.py --model Qwen/Qwen2.5-7B-Instruct --data ocr_dataset --out ocr_corrector_7b \
        --batch-size 2 --grad-accum 8
"""
from __future__ import annotations

import argparse
import os

# Transformers 5 can swap in faster kernels downloaded from the Hugging Face Hub. Without a
# Hub token that download is often rate limited, which stops training part way through, so
# use the standard PyTorch code. Set USE_HUB_KERNELS=YES to try the Hub kernels.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from datasets import load_from_disk
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from common import to_prompt_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", default="ocr_dataset")
    parser.add_argument("--out", default="ocr_corrector")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, e.g. for a test run")
    # The defaults follow the Scrambled Text paper: learning rate 5e-5, rank-stabilised LoRA
    # with r=64 and alpha=32, and a batch of 16 (8 with 2 accumulation steps), for one epoch
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1024, help="tokens per example")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--rslora", action=argparse.BooleanOptionalAction, default=True,
        help="rank-stabilised LoRA, which scales by alpha / sqrt(r) instead of alpha / r",
    )
    parser.add_argument("--train-examples", type=int, default=None, help="use only the first N")
    args = parser.parse_args()

    dataset = load_from_disk(args.data)
    columns = dataset["train"].column_names
    if args.train_examples:
        dataset["train"] = dataset["train"].select(range(args.train_examples))
    train = dataset["train"].map(to_prompt_completion, remove_columns=columns)
    validation = dataset["validation"].map(to_prompt_completion, remove_columns=columns)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # a fraction of the training steps
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        activation_checkpointing=True,
        max_length=args.max_length,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        eval_strategy="steps",
        eval_steps=200,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_rslora=args.rslora,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=train,
        eval_dataset=validation,
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.out)
    print(f"Saved the LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
