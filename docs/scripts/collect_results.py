"""
Collect the scores of the corrector runs shown in the docs into one small CSV.

Reads the JSON files that `examples/ocr_correction/run.sh` writes to `results/`, from the
two runs in the docs:

    ./run.sh 1.5B 7B                                  # fine-tuned with junk (the default)
    TAG=nojunk DATA_ARGS="--junk 0" ./run.sh 1.5B 7B  # fine-tuned without junk

and writes `docs/data/corrector_results.csv`: one row per text box for the OCR and for each
model, with its CER and WER, as typed and normalised (see `common.normalise` in the
example). `make_figures.py` makes the results table and plot from it.

    python docs/scripts/collect_results.py examples/ocr_correction/results
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "corrector_results.csv"
COLUMNS = ["system", "box", "cer", "wer", "cer_normalised", "wer_normalised"]


def system_name(path: Path) -> str:
    """'Qwen2.5-7B-Instruct_paragraphs_nojunk_tuned.json' -> 'Qwen2.5-7B fine-tuned'."""
    model = re.sub(r"-Instruct$", "", path.name.split("_")[0])
    if path.name.endswith("_base.json"):
        return f"{model} base"
    return f"{model} fine-tuned" + ("" if "_nojunk_" in path.name else " with junk")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="the results/ folder of the example")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    # By model, then base, fine-tuned, fine-tuned with junk
    stage = {"base": 0, "fine-tuned": 1, "fine-tuned with junk": 2}
    files = sorted(
        list(args.results.glob("*_paragraphs*_base.json"))
        + list(args.results.glob("*_paragraphs*_tuned.json")),
        key=lambda p: (float(re.search(r"([\d.]+)B", p.name)[1]), stage[system_name(p).split(" ", 1)[1]]),
    )
    rows = []
    for i, path in enumerate(files):
        run = json.loads(path.read_text(encoding="utf-8"))
        if i == 0:  # the OCR is the same in every file: take it once
            rows += [
                ["Tesseract OCR", r["id"], r["cer_before"], r["wer_before"],
                 r["norm_cer_before"], r["norm_wer_before"]]
                for r in run["rows"]
            ]
        rows += [
            [system_name(path), r["id"], r["cer_after"], r["wer_after"],
             r["norm_cer_after"], r["norm_wer_after"]]
            for r in run["rows"]
        ]
        print(f"{system_name(path)}: {len(run['rows'])} boxes from {path.name}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows([r[:2] + [f"{x:.4f}" for x in r[2:]] for r in rows])
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
