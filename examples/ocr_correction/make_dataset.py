"""
Make a synthetic OCR correction dataset: clean text from the web, corrupted with scrambledtext.

Clean text is streamed from the Hugging Face Hub, so nothing needs downloading first:
Project Gutenberg books (public domain) by default, or English Wikipedia. Each document is
split into chunks of whole paragraphs, and each chunk is corrupted at its own character
error rate, drawn between 1% and 10%, a realistic range for printed text. A share
of chunks is left clean, so the model also learns to leave correct text alone.

Documents are not shared between the train, validation and test splits.

    python make_dataset.py --out ocr_dataset
    python make_dataset.py --source wikipedia --train 20000 --out ocr_dataset_wiki
"""
from __future__ import annotations

import argparse
import random
import re
import warnings

from datasets import Dataset, DatasetDict, load_dataset

from scrambledtext import CorruptionEngine, load_example_distribs

GUTENBERG_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I)
GUTENBERG_END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", re.I)
# Transcribers' credits and notes, which are not part of the book
NOT_THE_BOOK = re.compile(
    r"produced by|transcriber|proofreading|gutenberg|e-?text|https?://|www\.", re.I
)


def gutenberg_documents(seed):
    books = load_dataset("manu/project_gutenberg", split="en", streaming=True)
    for book in books.shuffle(seed=seed, buffer_size=200):
        text = book["text"]
        start, end = GUTENBERG_START.search(text), GUTENBERG_END.search(text)
        if not start or not end:
            continue
        body = text[start.end() : end.start()]
        # Gutenberg wraps lines at about 70 characters: join the lines of each paragraph
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
        yield [p for p in paragraphs if not NOT_THE_BOOK.search(p)]


def wikipedia_documents(seed):
    articles = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for article in articles.shuffle(seed=seed, buffer_size=1000):
        yield [" ".join(p.split()) for p in article["text"].split("\n")]


def chunks(paragraphs, words_per_chunk, max_chunks):
    """
    Group whole paragraphs into chunks of about `words_per_chunk` words, and never more than
    1.5 times that, so that the OCR text and its correction fit in the context.
    """
    limit = 1.5 * words_per_chunk
    chunk, length, made = [], 0, 0
    for paragraph in paragraphs:
        n = len(paragraph.split())
        if n < 8 or n > limit:  # headings and contents lines; paragraphs too long to fit
            continue
        if length + n > limit:
            yield "\n".join(chunk)
            chunk, length, made = [], 0, made + 1
            if made >= max_chunks:
                return
        chunk.append(paragraph)
        length += n
        if length >= words_per_chunk:
            yield "\n".join(chunk)
            chunk, length, made = [], 0, made + 1
            if made >= max_chunks:
                return


def corrupt(engine, text, rng, clean_share, cer_range):
    """
    Corrupt `text` at a random CER, with a WER of 2.5 to 4.5 times it: in real Tesseract
    output of 19th-century print (see `load_example_ocr`) the WER is about 4 times the CER.
    """
    if rng.random() < clean_share:
        return text, 0.0, 0.0
    engine.target_cer = rng.uniform(*cer_range)
    engine.target_wer = min(1.0, engine.target_cer * rng.uniform(2.5, 4.5))
    with warnings.catch_warnings():
        # An unreachable target is reported, and the measured rates are kept below
        warnings.simplefilter("ignore", RuntimeWarning)
        ocr, wer, cer, _ = engine.corrupt_text(text)
    return ocr, wer, cer


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=["gutenberg", "wikipedia"], default="gutenberg")
    parser.add_argument("--train", type=int, default=10000, help="training examples")
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--words", type=int, default=150, help="words per example")
    parser.add_argument("--per-document", type=int, default=20, help="most chunks per document")
    parser.add_argument("--cer", type=float, nargs=2, default=(0.01, 0.10), metavar=("MIN", "MAX"))
    parser.add_argument("--clean-share", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="ocr_dataset")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    engine = CorruptionEngine.from_distributions(load_example_distribs(), seed=args.seed)
    documents = {"gutenberg": gutenberg_documents, "wikipedia": wikipedia_documents}[
        args.source
    ](args.seed)

    wanted = {"test": args.test, "validation": args.validation, "train": args.train}
    rows = {split: [] for split in wanted}
    splits = iter(wanted)
    split = next(splits)
    for doc_id, paragraphs in enumerate(documents):
        # Fill the splits in turn, a whole document at a time, so none is shared
        while len(rows[split]) >= wanted[split]:
            split = next(splits, None)
            if split is None:
                break
        if split is None:
            break
        for text in chunks(paragraphs, args.words, args.per_document):
            ocr, wer, cer = corrupt(engine, text, rng, args.clean_share, args.cer)
            rows[split].append({"text": text, "ocr": ocr, "wer": wer, "cer": cer, "doc": doc_id})
        print(f"\r{', '.join(f'{s} {len(r)}' for s, r in rows.items())}", end="", flush=True)
    print()

    dataset = DatasetDict(
        {split: Dataset.from_list(r[: wanted[split]]) for split, r in rows.items()}
    )
    dataset.save_to_disk(args.out)
    print(dataset)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
