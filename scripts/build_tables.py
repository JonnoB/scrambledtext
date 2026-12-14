"""
Build the bundled corruption tables from the OverProof datasets, optionally with BLN600.

The bundled tables are learnt from OverProof evaluation datasets 2 and 3 (Evershed, J.,
Fitch, K.: Correcting noisy OCR: context beats confusion. DATeCH '14, pp 45-51, 2014,
https://doi.org/10.1145/2595188.2595200). BLN600 (https://aclanthology.org/2024.lrec-main.219) is licensed CC BY-NC-ND
4.0, so tables learnt from it are not bundled; pass --bln600 to add it to tables for your
own use.

The data is not in the repository. Download it and lay it out like this:

    data/overproof_dataset2.txt
    data/overproof_dataset3.txt
    data/BLN600/Ground Truth/*.txt     only for --bln600
    data/BLN600/OCR Text/*.txt

BLN600 pairs a multi-line ground truth transcription of each article with its OCR text on
one line, so each article is aligned as a whole, after collapsing runs of whitespace to
one space, and with the U+FFFD that GALE's export put in place of every `£` turned back
into `£`. The OverProof files are line aligned: each line is `OCR||@@||ground truth`,
optionally followed by `||@@||` and OverProof's own correction, which is ignored.

Two things in the aligned lines are not character errors, and are taken out first:

- **Hyphenation.** Where a word is hyphenated across two lines, OverProof's ground truth
  has the whole word on the first line, while the OCR has its second part at the start of
  the next line. Left alone, that second part counts as an insertion. It is moved back up
  to the OCR line above, joined to the first part without the hyphen.
- **Junk.** Runs of junk (see `scrambledtext.is_junk`) are learnt into their own table,
  `junk_distribs.json`, and left out of the character tables, so that using both does not
  count them twice.

OverProof dataset 1 (the Sydney Morning Herald, corrected by Trove volunteers) is not used:
its ground truth is crowd corrected and still contains OCR errors, and at about 56 million
characters it would outweigh the hand-corrected datasets 25 to 1.

Usage:
    python scripts/build_tables.py [--data DATA_DIR] [--out OUT_JSON] [--bln600]
"""
from __future__ import annotations

import argparse
import glob
import os
import re

from rapidfuzz.distance import Levenshtein

from scrambledtext import JunkDistributions, ProbabilityDistributions, align_texts, strip_junk

GAP = "\ue000"  # A private-use character, so it cannot occur in the text
OVERPROOF_HEADER = "*$*OVERPROOF*$*"
OVERPROOF_SEPARATOR = "||@@||"


def bln600_pairs(root):
    """Yield (ground truth, OCR) pairs, one per BLN600 article."""
    for gt_path in sorted(glob.glob(os.path.join(root, "Ground Truth", "*.txt"))):
        ocr_path = os.path.join(root, "OCR Text", os.path.basename(gt_path))
        with open(gt_path, encoding="utf-8") as f:
            gt = " ".join(f.read().split())
        with open(ocr_path, encoding="utf-8") as f:
            # GALE's OCR export replaced every £ with U+FFFD; that is not an OCR error
            ocr = " ".join(f.read().replace("\ufffd", "£").split())
        yield gt, ocr


def overproof_articles(path):
    """Yield the articles of an OverProof evaluation file, each a list of (ground truth, OCR) lines."""
    article = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith(OVERPROOF_HEADER):
                if article:
                    yield article
                article = []
                continue
            columns = line.split(OVERPROOF_SEPARATOR)
            if len(columns) < 2:
                continue
            ocr, gt = columns[0], columns[1]
            # A line with nothing on one side is an alignment artefact, not an OCR error
            if gt.strip() and ocr.strip():
                article.append((gt, ocr))
    if article:
        yield article


def letters(word):
    return re.sub(r"[^\w]", "", word).lower()


def rejoin_hyphenation(article):
    """
    Move the second part of a word hyphenated across two lines back up to the OCR line above,
    where the ground truth has the whole word. Returns the lines and the number of words moved.
    """
    lines = [list(pair) for pair in article]
    moved = 0
    for k in range(len(lines) - 1):
        gt, ocr = lines[k]
        next_gt, next_ocr = lines[k + 1]
        gt_words, ocr_words, next_words = gt.split(), ocr.split(), next_ocr.split()
        if not (gt_words and ocr_words and next_words):
            continue
        whole, part, rest = letters(gt_words[-1]), ocr_words[-1], next_words[0]
        joined = letters(part.rstrip("-¬~=") + rest)
        if len(letters(rest)) < 2 or len(whole) < 4 or letters(part) == whole:
            continue
        # The ground truth's next line must not start with this part itself
        next_gt_words = next_gt.split()
        if next_gt_words and Levenshtein.normalized_similarity(letters(next_gt_words[0]), letters(rest)) >= 0.7:
            continue
        # The joined word must match the ground truth, and clearly better than the part alone
        similarity = Levenshtein.normalized_similarity(joined, whole)
        if similarity >= 0.7 and similarity >= Levenshtein.normalized_similarity(letters(part), whole) + 0.2:
            ocr_words[-1] = part.rstrip("-¬~=") + rest
            lines[k][1] = " ".join(ocr_words)
            lines[k + 1][1] = " ".join(next_words[1:])
            moved += 1
    # A line left with nothing on one side, once its part has moved, is dropped
    return [(gt, ocr) for gt, ocr in lines if gt.strip() and ocr.strip()], moved


def overproof_pairs(path):
    """Yield (ground truth, OCR) pairs, one per line of an OverProof evaluation file."""
    moved = 0
    for article in overproof_articles(path):
        article, n = rejoin_hyphenation(article)
        moved += n
        yield from article
    print(f"{os.path.basename(path)}: rejoined {moved} words hyphenated across lines")


def aligned_pairs(data_dir, bln600=False, junk=None):
    """
    Yield aligned (ground truth, OCR) pairs with their junk removed, after adding it to
    `junk` if given. BLN600 articles are aligned whole, not by line, so they add no junk.
    """
    sources = {
        "OverProof 2": overproof_pairs(os.path.join(data_dir, "overproof_dataset2.txt")),
        "OverProof 3": overproof_pairs(os.path.join(data_dir, "overproof_dataset3.txt")),
    }
    if bln600:
        sources["BLN600"] = bln600_pairs(os.path.join(data_dir, "BLN600"))
    for name, pairs in sources.items():
        count = chars = 0
        for gt, ocr in pairs:
            count += 1
            chars += len(gt)
            aligned = align_texts(gt, ocr, gap_char=GAP)
            if junk is not None and name != "BLN600":
                junk.update(*aligned)
            yield strip_junk(*aligned, gap_char=GAP)
        print(f"{name}: {count} pairs, {chars} ground truth characters")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=os.path.join(repo, "data"))
    parser.add_argument(
        "--out", default=os.path.join(repo, "src", "scrambledtext", "corruption_distribs.json")
    )
    parser.add_argument(
        "--junk-out", default=os.path.join(repo, "src", "scrambledtext", "junk_distribs.json")
    )
    parser.add_argument(
        "--bln600", action="store_true", help="also learn from BLN600 (not for redistribution)"
    )
    args = parser.parse_args()

    junk = JunkDistributions(gap_char=GAP)
    probs = ProbabilityDistributions(aligned_pairs(args.data, args.bln600, junk), gap_char=GAP)
    probs.save_to_json(args.out)
    rates = probs.calculate_joint_probabilities()
    print("Overall rates:", {k: round(v, 4) for k, v in rates.items()})
    print(f"Wrote {len(probs.conditional) - 1} characters to {args.out}")
    junk.save_to_json(args.junk_out)
    rates = {k: round(v, 4) for k, v in junk.rates().items()}
    print(f"Junk: {sum(junk.places.values())} runs in {junk.lines} lines, rates {rates}; wrote {args.junk_out}")


if __name__ == "__main__":
    main()
