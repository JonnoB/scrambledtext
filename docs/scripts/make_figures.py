"""Make the docs' generated figures and tables from the bundled tables.

Run before building the docs:

    python docs/scripts/make_figures.py

Output goes to ``docs/generated/`` and ``docs/images/generated/`` (not committed), so the
numbers and figures always show what the installed library does.
"""

from __future__ import annotations

import gzip
import json
import statistics
import warnings
from importlib import resources
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from scrambledtext import CorruptionEngine, load_example_distribs, load_example_ocr  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]
TEXT_OUT = DOCS / "generated"
RESULTS = DOCS / "data" / "corrector_results"  # evaluate_corrector.py output, committed
ADVERT_PAGE = "TTW-1867-12-21_page_12"  # small-print adverts that Tesseract cannot read
IMAGE_OUT = DOCS / "images" / "generated"
RUNS = 40

# Public domain: the opening of A Tale of Two Cities (Dickens, 1859)
PASSAGE = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, it "
    "was the age of foolishness, it was the epoch of belief, it was the epoch of "
    "incredulity, it was the season of Light, it was the season of Darkness, it was the "
    "spring of hope, it was the winter of despair, we had everything before us, we had "
    "nothing before us, we were all going direct to Heaven, we were all going direct the "
    "other way - in short, the period was so far like the present period, that some of "
    "its noisiest authorities insisted on its being received, for good or for evil, in "
    "the superlative degree of comparison only. There were a king with a large jaw and a "
    "queen with a plain face, on the throne of England; there were a king with a large "
    "jaw and a queen with a fair face, on the throne of France."
)
SENTENCE = "It was the best of times, it was the worst of times."

# Reference palette (dataviz skill), slots 1-3, light and dark steps
THEMES = {
    "light": {
        "series": ["#257de0", "#f47230", "#00b894"],
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
    },
    "dark": {
        "series": ["#338ced", "#e76624", "#00a888"],
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
    },
}

# Series for each panel: (fixed target, x values). Only reachable combinations.
CER_PANEL = {0.2: [0.04, 0.06, 0.08, 0.1, 0.15, 0.2], 0.5: [0.1, 0.15, 0.2, 0.3], 1.0: [0.2, 0.3, 0.4]}
WER_PANEL = {0.05: [0.05, 0.1, 0.15, 0.2, 0.25], 0.1: [0.1, 0.2, 0.3, 0.4, 0.5], 0.2: [0.2, 0.4, 0.6, 0.8, 1.0]}


def measure(tables, target_wer, target_cer, seed=0):
    """Average measured WER and CER over RUNS corruptions of the passage."""
    engine = CorruptionEngine.from_distributions(
        tables, target_wer=target_wer, target_cer=target_cer, seed=seed
    )
    wers, cers = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(RUNS):
            _, wer, cer, _ = engine.corrupt_text(PASSAGE)
            wers.append(wer)
            cers.append(cer)
    reachable = not any(issubclass(w.category, RuntimeWarning) for w in caught)
    return statistics.mean(wers), statistics.mean(cers), reachable


def plot(results, theme_name):
    theme = THEMES[theme_name]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=160)
    fig.patch.set_alpha(0)
    panels = [
        (axes[0], results["cer"], "Target CER", "Measured CER", "target WER"),
        (axes[1], results["wer"], "Target WER", "Measured WER", "target CER"),
    ]
    for ax, series, xlabel, ylabel, series_name in panels:
        ax.set_facecolor("none")
        top = max(max(max(xs), max(ys)) for xs, ys in series.values()) * 1.08
        ax.plot([0, top], [0, top], color=theme["muted"], lw=1, ls=(0, (4, 3)), zorder=1,
                label="on target")
        for colour, (fixed, (xs, ys)) in zip(theme["series"], series.items()):
            ax.plot(xs, ys, color=colour, lw=2, marker="o", ms=5, zorder=3,
                    label=f"{series_name} {fixed:g}")
            ax.annotate(f"{series_name} {fixed:g}", (xs[-1], ys[-1]), xytext=(6, 0),
                        textcoords="offset points", color=theme["text"], fontsize=10,
                        va="center")
        ax.set_xlim(0, top * 1.35)
        ax.set_ylim(0, top)
        ax.set_xlabel(xlabel, color=theme["text"], fontsize=11)
        ax.set_ylabel(ylabel, color=theme["text"], fontsize=11)
        ax.grid(True, color=theme["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(theme["muted"])
        ax.tick_params(colors=theme["muted"], labelcolor=theme["text"], labelsize=10)
        legend = ax.legend(frameon=False, fontsize=9.5, loc="upper left")
        for text in legend.get_texts():
            text.set_color(theme["text"])
    fig.tight_layout()
    suffix = "" if theme_name == "light" else "-dark"
    fig.savefig(IMAGE_OUT / f"targeting{suffix}.png", transparent=True)
    plt.close(fig)


def style_axes(ax, theme, xlabel, ylabel):
    ax.set_facecolor("none")
    ax.set_xlabel(xlabel, color=theme["text"], fontsize=11)
    ax.set_ylabel(ylabel, color=theme["text"], fontsize=11)
    ax.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["muted"])
    ax.tick_params(colors=theme["muted"], labelcolor=theme["text"], labelsize=10)


def save(fig, name, theme_name):
    fig.tight_layout()
    suffix = "" if theme_name == "light" else "-dark"
    fig.savefig(IMAGE_OUT / f"{name}{suffix}.png", transparent=True)
    plt.close(fig)


def plot_ocr_cer(boxes, theme_name):
    """Histogram of the CER of each box of the example OCR, the advert page stacked on top."""
    theme = THEMES[theme_name]
    width = 0.025
    bins = [i * width for i in range(int(1 / width) + 1)]
    adverts = [min(b["cer"], 0.999) for b in boxes if b["id"].startswith(ADVERT_PAGE)]
    others = [min(b["cer"], 0.999) for b in boxes if not b["id"].startswith(ADVERT_PAGE)]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160)
    fig.patch.set_alpha(0)
    ax.hist([others, adverts], bins=bins, stacked=True, color=theme["series"][:2],
            edgecolor=theme["surface"], linewidth=1.5,
            label=["text boxes", "small-print advert page"])
    median = statistics.median(b["cer"] for b in boxes)
    ax.axvline(median, color=theme["muted"], lw=1, ls=(0, (4, 3)))
    ax.annotate(f"median {median:.1%}", (median, ax.get_ylim()[1] * 0.92), xytext=(6, 0),
                textcoords="offset points", color=theme["text"], fontsize=10)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    style_axes(ax, theme, "CER of the Tesseract OCR", "Text boxes")
    legend = ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    for text in legend.get_texts():
        text.set_color(theme["text"])
    save(fig, "example_ocr_cer", theme_name)


def side_by_side(box, lines=6):
    truth = [l for l in box["ground_truth"].splitlines() if l.strip()][:lines]
    ocr = [l for l in box["ocr"].splitlines() if l.strip()][:lines]
    width = max(len(l) for l in truth)
    rows = [f"{'Ground truth'.ljust(width)}   Tesseract", ""]
    rows += [f"{t.ljust(width)}   {o}" for t, o in zip(truth, ocr)]
    return "```text\n" + "\n".join(rows) + "\n```"


def ocr_samples(boxes):
    with resources.files("scrambledtext").joinpath("example_ocr.json.gz").open("rb") as f:
        tesseract = json.loads(gzip.decompress(f.read()))["tesseract"]
    chars = sum(len(" ".join(b["ground_truth"].split())) for b in boxes)
    overall = sum(b["cer"] * len(" ".join(b["ground_truth"].split())) for b in boxes) / chars
    median = statistics.median(b["cer"] for b in boxes)
    typical = min(boxes, key=lambda b: abs(b["cer"] - median))
    worst = max(boxes, key=lambda b: b["cer"])
    adverts = [b for b in boxes if b["id"].startswith(ADVERT_PAGE)]
    return "\n".join([
        f"The OCR was made with Tesseract {tesseract['version']} "
        f"(`{' '.join(tesseract['args'])}`). Over the {len(boxes)} boxes, "
        f"{chars:,} characters of ground truth, the CER is {overall:.1%}; the median box "
        f"has a CER of {median:.1%}.",
        "",
        f"A typical box (`{typical['id']}`, CER {typical['cer']:.1%}):",
        "",
        side_by_side(typical),
        "",
        f"The worst box (`{worst['id']}`, CER {worst['cer']:.1%}) is one of the "
        f"{len(adverts)} small-print adverts on a single page (`{ADVERT_PAGE}`), where "
        f"Tesseract reads almost nothing:",
        "",
        side_by_side(worst),
    ])


def load_results():
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]


def results_table(runs):
    rows = ["| Model | CER | CER reduction | WER | WER reduction |", "|---|---|---|---|---|"]
    first = runs[0]["summary"]
    rows.append(f"| Tesseract OCR, uncorrected | {first['cer_before']:.1%} | | {first['wer_before']:.1%} | |")
    for run in runs:
        s = run["summary"]
        rows.append(f"| {run['label']} | {s['cer_after']:.1%} | {s['cer_reduction']:.0%} | "
                    f"{s['wer_after']:.1%} | {s['wer_reduction']:.0%} |")
    return "\n".join(rows)


def plot_results(runs, theme_name):
    """For each run, the CER of each box before and after correction."""
    theme = THEMES[theme_name]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs) + 0.6, 4.4), dpi=160,
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_alpha(0)
    floor = 1e-3  # a perfect correction has a CER of 0, drawn at this floor
    for ax, run in zip(axes[0], runs):
        # Corrections that ramble can have a CER above 100%: pin them to the top edge
        before = [min(max(r["cer_before"], floor), 1.9) for r in run["rows"]]
        after = [min(max(r["cer_after"], floor), 1.9) for r in run["rows"]]
        ax.plot([floor, 2], [floor, 2], color=theme["muted"], lw=1, ls=(0, (4, 3)), zorder=1)
        ax.scatter(before, after, s=16, color=theme["series"][0], edgecolor=theme["surface"],
                   linewidth=0.6, zorder=3)
        better = sum(r["cer_after"] < r["cer_before"] for r in run["rows"]) / len(run["rows"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(floor * 0.8, 2)
        ax.set_ylim(floor * 0.8, 2)
        ax.set_title(run["label"], color=theme["text"], fontsize=11, loc="left")
        ax.text(0.97, 0.04, f"{better:.0%} of boxes improved\n(below the line)",
                transform=ax.transAxes, ha="right", va="bottom", color=theme["text"], fontsize=9.5)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
        style_axes(ax, theme, "CER before correction", "CER after correction" if ax is axes[0][0] else "")
    save(fig, "corrector_results", theme_name)


def accuracy_table(tables):
    rows = []
    for target_wer, target_cer in [(0.1, 0.03), (0.2, 0.05), (0.2, 0.1), (0.3, 0.1),
                                   (0.5, 0.15), (0.5, 0.2), (1.0, 0.3)]:
        wer, cer, _ = measure(tables, target_wer, target_cer)
        rows.append(f"| {target_wer:g} | {target_cer:g} | {wer:.3f} | {cer:.3f} |")
    return "\n".join(
        ["| Target WER | Target CER | Measured WER | Measured CER |", "|---|---|---|---|", *rows]
    )


def examples(tables):
    lines = [f"original  {SENTENCE}"]
    for target_cer in (0.02, 0.05, 0.1, 0.2):
        engine = CorruptionEngine.from_distributions(
            tables, target_wer=min(1.0, target_cer * 3), target_cer=target_cer, seed=3
        )
        lines.append(f"CER {target_cer:<5g} {engine.corrupt_text(SENTENCE)[0]}")
    return "```text\n" + "\n".join(lines) + "\n```"


def index_example(tables):
    # Must match the example on docs/index.md
    engine = CorruptionEngine.from_distributions(tables, target_wer=0.2, target_cer=0.05, seed=42)
    corrupted_text, *_ = engine.corrupt_text("The quick brown fox jumps over the lazy dog.")
    return "Output:\n\n```text\n" + corrupted_text + "\n```"


def main():
    TEXT_OUT.mkdir(parents=True, exist_ok=True)
    IMAGE_OUT.mkdir(parents=True, exist_ok=True)
    tables = load_example_distribs()

    results = {"cer": {}, "wer": {}}
    # Keep only combinations the engine can reach (no warning), so lines show accuracy
    for target_wer, cers in CER_PANEL.items():
        points = [(c, measure(tables, target_wer, c)) for c in cers]
        points = [(c, m[1]) for c, m in points if m[2]]
        results["cer"][target_wer] = tuple(map(list, zip(*points)))
    for target_cer, wers in WER_PANEL.items():
        points = [(w, measure(tables, w, target_cer)) for w in wers]
        points = [(w, m[0]) for w, m in points if m[2]]
        results["wer"][target_cer] = tuple(map(list, zip(*points)))
    for theme in THEMES:
        plot(results, theme)

    boxes = load_example_ocr()
    for theme in THEMES:
        plot_ocr_cer(boxes, theme)
    (TEXT_OUT / "example_ocr.md").write_text(ocr_samples(boxes) + "\n")

    runs = load_results()
    if runs:
        for theme in THEMES:
            plot_results(runs, theme)
        (TEXT_OUT / "corrector_results.md").write_text(
            results_table(runs)
            + "\n\n![CER of each text box before and after correction]"
            "(images/generated/corrector_results.png#only-light)\n"
            "![CER of each text box before and after correction]"
            "(images/generated/corrector_results-dark.png#only-dark)\n\n"
            "Each point is a text box; points below the dashed line were improved by the "
            "correction.\n"
        )
    else:
        (TEXT_OUT / "corrector_results.md").write_text(
            "*No results yet: add `evaluate_corrector.py` output to `docs/data/corrector_results/`.*\n"
        )

    (TEXT_OUT / "accuracy.md").write_text(accuracy_table(tables) + "\n")
    (TEXT_OUT / "examples.md").write_text(examples(tables) + "\n")
    (TEXT_OUT / "index_example.md").write_text(index_example(tables) + "\n")
    print(f"Wrote figures to {IMAGE_OUT} and tables to {TEXT_OUT}")


if __name__ == "__main__":
    main()
