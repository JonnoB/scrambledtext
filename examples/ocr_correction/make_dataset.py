"""
Make a synthetic OCR correction dataset: clean text from the web, corrupted with scrambledtext.

Clean text is streamed from the Hugging Face Hub, so nothing needs downloading first:
Project Gutenberg books (public domain) by default, or English Wikipedia. Each document is
split into chunks of paragraphs, and some chunks start or stop mid-sentence, as a crop of
a page does: a model trained only on whole paragraphs learns that a correction ends at a
full stop, and keeps writing when the text it is given stops mid-sentence.

With `--layout paragraphs` (the default) each paragraph is one line, and the model is
used on OCR whose lines have been joined (see `common.unwrap`). With `--layout lines` the
text is laid out like a newspaper column: short lines, with words hyphenated across them.

Each chunk is corrupted at its own character error rate, drawn between 1% and 10%, a
realistic range for printed text, and junk is added (see `scrambledtext.JunkInserter`):
the runs of marks an OCR engine reads from specks, rules and column edges. A share of chunks is left clean, so the model also
learns to leave correct text alone.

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

from common import LAYOUTS, unwrap
from scrambledtext import (
    CorruptionEngine,
    JunkInserter,
    character_error_rate,
    load_example_distribs,
    load_example_junk,
    word_error_rate,
)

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
    Group paragraphs into chunks of about `words_per_chunk` words, and never more than
    1.5 times that, so that the OCR text and its correction fit in the context.
    """
    limit = 1.5 * words_per_chunk
    chunk, length, made = [], 0, 0
    for paragraph in paragraphs:
        n = len(paragraph.split())
        if n < 8 or n > limit:  # headings and contents lines; paragraphs too long to fit
            continue
        if length + n > limit:
            yield chunk
            chunk, length, made = [], 0, made + 1
            if made >= max_chunks:
                return
        chunk.append(paragraph)
        length += n
        if length >= words_per_chunk:
            yield chunk
            chunk, length, made = [], 0, made + 1
            if made >= max_chunks:
                return


def cut(paragraphs, rng, share):
    """
    With probability `share` at each end, start or stop the chunk at a random word of its
    first or last paragraph, as when a column is cropped mid-sentence.
    """
    paragraphs = [p.split() for p in paragraphs]
    if rng.random() < share and len(paragraphs[0]) > 3:
        first = paragraphs[0]
        paragraphs[0] = first[rng.randrange(1, len(first) - 2) :]
    if rng.random() < share and len(paragraphs[-1]) > 3:
        last = paragraphs[-1]
        paragraphs[-1] = last[: rng.randrange(3, len(last))]
    return paragraphs


def wrap(paragraphs, width, rng, hyphenate=0.65):
    """
    Break each paragraph (a list of words) into lines of at most `width` characters. A word
    that does not fit is split across the line break with a hyphen, with probability
    `hyphenate`, when the part left on the line is at least two letters and the rest three.
    """
    lines = []
    for words in paragraphs:
        line = ""
        for word in words:
            if not line:
                line = word
            elif len(line) + 1 + len(word) <= width:
                line += " " + word
            else:
                room = width - len(line) - 2  # the space and the hyphen
                if room >= 2 and len(word) >= 5 and word.isalpha() and rng.random() < hyphenate:
                    split = rng.randint(2, min(room, len(word) - 3))
                    lines.append(f"{line} {word[:split]}-")
                    line = word[split:]
                else:
                    lines.append(line)
                    line = word
        lines.append(line)
    return "\n".join(lines)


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
    # The paper found a few thousand examples enough: these models learn the task quickly
    parser.add_argument("--train", type=int, default=2000, help="training examples")
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--words", type=int, default=150, help="words per example")
    parser.add_argument("--per-document", type=int, default=20, help="most chunks per document")
    parser.add_argument("--cer", type=float, nargs=2, default=(0.01, 0.10), metavar=("MIN", "MAX"))
    parser.add_argument("--clean-share", type=float, default=0.1)
    parser.add_argument("--layout", choices=LAYOUTS, default="paragraphs")
    parser.add_argument(
        "--junk", type=float, default=3.0,
        help="how much junk to add, as a multiple of the bundled junk table's rates (0 for none). "
        "The table is learnt from fairly clean newspaper OCR; the bundled Tesseract OCR of "
        "19th-century periodicals has about 3 to 4 times as much",
    )
    parser.add_argument(
        "--width", type=int, nargs=2, default=(40, 65), metavar=("MIN", "MAX"),
        help="with --layout lines: the line width in characters, drawn per chunk",
    )
    parser.add_argument(
        "--cut-share", type=float, default=0.25,
        help="chance that a chunk starts, and separately ends, mid-sentence",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="ocr_dataset")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    engine = CorruptionEngine.from_distributions(load_example_distribs(), seed=args.seed)
    junk = JunkInserter(load_example_junk(), strength=args.junk, seed=args.seed)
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
        for chunk in chunks(paragraphs, args.words, args.per_document):
            parts = cut(chunk, rng, args.cut_share)
            width = rng.randint(*args.width)
            # The OCR is made from the text in column lines, so that junk falls at line ends
            # as it does on a page; for the paragraphs layout its lines are then joined
            if args.layout == "lines":
                text = columns = wrap(parts, width, rng)
            else:
                text = "\n".join(" ".join(words) for words in parts)
                columns = "\n\n".join(wrap([words], width, rng) for words in parts)
            ocr, _, _ = corrupt(engine, columns, rng, args.clean_share, args.cer)
            if ocr != columns:  # clean examples stay clean
                ocr = junk.insert(ocr)
            if args.layout == "paragraphs":
                ocr = "\n".join(unwrap(p) for p in ocr.split("\n\n"))
            flat_text, flat_ocr = " ".join(text.split()), " ".join(ocr.split())
            rows[split].append({
                "text": text,
                "ocr": ocr,
                "wer": word_error_rate(flat_text, flat_ocr),
                "cer": character_error_rate(flat_text, flat_ocr),
                "doc": doc_id,
            })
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
