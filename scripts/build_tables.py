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

from scrambledtext import ProbabilityDistributions, align_texts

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


def overproof_pairs(path):
    """Yield (ground truth, OCR) pairs, one per line of an OverProof evaluation file."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith(OVERPROOF_HEADER):
                continue
            columns = line.split(OVERPROOF_SEPARATOR)
            if len(columns) < 2:
                continue
            ocr, gt = columns[0], columns[1]
            # A line with nothing on one side is an alignment artefact, not an OCR error
            if gt.strip() and ocr.strip():
                yield gt, ocr


def aligned_pairs(data_dir, bln600=False):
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
            yield align_texts(gt, ocr, gap_char=GAP)
        print(f"{name}: {count} pairs, {chars} ground truth characters")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=os.path.join(repo, "data"))
    parser.add_argument(
        "--out", default=os.path.join(repo, "scrambledtext", "corruption_distribs.json")
    )
    parser.add_argument(
        "--bln600", action="store_true", help="also learn from BLN600 (not for redistribution)"
    )
    args = parser.parse_args()

    probs = ProbabilityDistributions(aligned_pairs(args.data, args.bln600), gap_char=GAP)
    probs.save_to_json(args.out)
    rates = probs.calculate_joint_probabilities()
    print("Overall rates:", {k: round(v, 4) for k, v in rates.items()})
    print(f"Wrote {len(probs.conditional) - 1} characters to {args.out}")


if __name__ == "__main__":
    main()
