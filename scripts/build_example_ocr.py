"""
Build the bundled example OCR set: NCSE v2 ground truth with Tesseract OCR of the same crops.

The NCSE v2 dataset (CC BY 4.0) has, for each text box cropped from a page of a 19th-century
periodical in the Nineteenth-Century Serials Edition (NCSE), a human transcription with its
line breaks. This script runs Tesseract over every crop and stores the OCR next to the
ground truth, so the example is real OCR output that needs no download and no Tesseract.

All crops are kept, including a page of small-print adverts that Tesseract cannot read:
it shows that some OCR is too damaged to correct.

The data is not in the repository. Lay it out like this:

    data/ncsev2/ground_truth/<name>_box_page_id_<box>.txt
    data/ncsev2/ncse_cropped_images/<name>_<box>.png

Usage:
    python scripts/build_example_ocr.py [--data DATA_DIR] [--out OUT_JSON_GZ]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from scrambledtext import character_error_rate, word_error_rate

TESSERACT_ARGS = ["--psm", "6", "-l", "eng"]  # one uniform block of text, English


def tesseract_version():
    out = subprocess.run(["tesseract", "--version"], capture_output=True, text=True)
    return (out.stdout or out.stderr).split()[1]


def ocr(image_path):
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}  # the files run in parallel instead
    out = subprocess.run(
        ["tesseract", image_path, "-", *TESSERACT_ARGS], capture_output=True, text=True, env=env
    )
    if out.returncode != 0:
        raise RuntimeError(f"tesseract failed on {image_path}: {out.stderr}")
    return out.stdout.strip()


def build_row(root, name):
    with open(os.path.join(root, "ground_truth", name + ".txt"), encoding="utf-8") as f:
        ground_truth = f.read().strip()
    page, box = name.split("_box_page_id_")
    text = ocr(os.path.join(root, "ncse_cropped_images", f"{page}_{box}.png"))
    publication, rest = page.split("-", 1)
    date, page_number = rest.split("_page_")
    flat_gt, flat_ocr = " ".join(ground_truth.split()), " ".join(text.split())
    return {
        "id": f"{page}_{box}",
        "publication": publication,
        "date": date,
        "page": page_number,
        "ground_truth": ground_truth,
        "ocr": text,
        "cer": round(character_error_rate(flat_gt, flat_ocr), 4),
        "wer": round(word_error_rate(flat_gt, flat_ocr), 4),
    }


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=os.path.join(repo, "data", "ncsev2"))
    parser.add_argument(
        "--out", default=os.path.join(repo, "src", "scrambledtext", "example_ocr.json.gz")
    )
    args = parser.parse_args()

    names = sorted(f[:-4] for f in os.listdir(os.path.join(args.data, "ground_truth")))
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(lambda n: build_row(args.data, n), names))

    data = {
        "description": "NCSE v2 ground truth (CC BY 4.0) with Tesseract OCR of the same crops",
        "tesseract": {"version": tesseract_version(), "args": TESSERACT_ARGS},
        "rows": rows,
    }
    # mtime=0 so that rebuilding unchanged data gives an identical file
    with gzip.GzipFile(args.out, "wb", mtime=0) as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))

    chars = sum(len(" ".join(r["ground_truth"].split())) for r in rows)
    cer = sum(r["cer"] * len(" ".join(r["ground_truth"].split())) for r in rows) / chars
    print(f"{len(rows)} crops, {chars} ground truth characters, overall CER {cer:.3f}")
    print(f"Tesseract {data['tesseract']['version']}; wrote {args.out}")


if __name__ == "__main__":
    main()
