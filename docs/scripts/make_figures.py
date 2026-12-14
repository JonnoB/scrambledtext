"""Make the docs' generated figures and tables from the bundled tables.

Run before building the docs:

    python docs/scripts/make_figures.py

Output goes to ``docs/generated/`` and ``docs/images/generated/`` (not committed), so the
numbers and figures always show what the installed library does.
"""

from __future__ import annotations

import csv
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
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from scrambledtext import CorruptionEngine, load_example_distribs, load_example_ocr  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]
TEXT_OUT = DOCS / "generated"
RESULTS = DOCS / "data" / "corrector_results.csv"  # from collect_results.py, committed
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

# Matplotlib's default palette (tab10), first three colours, in both themes
TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c"]
THEMES = {
    "light": {
        "series": TAB10,
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
    },
    "dark": {
        "series": TAB10,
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
    theme = use_theme(theme_name)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    panels = [
        (axes[0], results["cer"], "Target CER", "Measured CER", "target WER"),
        (axes[1], results["wer"], "Target WER", "Measured WER", "target CER"),
    ]
    for ax, series, xlabel, ylabel, series_name in panels:
        data = pd.DataFrame([
            {"target": x, "measured": y, "series": f"{series_name} {fixed:g}"}
            for fixed, (xs, ys) in series.items() for x, y in zip(xs, ys)
        ])
        top = data[["target", "measured"]].max().max() * 1.08
        ax.plot([0, top], [0, top], color=theme["muted"], lw=1, ls=(0, (4, 3)), zorder=1,
                label="on target")
        sns.lineplot(data, x="target", y="measured", hue="series", marker="o", lw=2,
                     markersize=6, markeredgecolor="none", ax=ax)
        for name, group in data.groupby("series", sort=False):
            ax.annotate(name, (group["target"].iloc[-1], group["measured"].iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", fontsize=10, va="center")
        ax.set(xlim=(0, top * 1.35), ylim=(0, top), xlabel=xlabel, ylabel=ylabel)
        ax.legend(title=None, fontsize=9.5, loc="upper left")
    save(fig, "targeting", theme_name)


def use_theme(theme_name):
    """Seaborn's whitegrid style, recoloured for the docs' light or dark theme."""
    theme = THEMES[theme_name]
    sns.set_theme(style="whitegrid", palette=theme["series"], rc={
        "figure.dpi": 160,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.transparent": True,
        "text.color": theme["text"],
        "axes.labelcolor": theme["text"],
        "xtick.color": theme["text"],
        "ytick.color": theme["text"],
        "axes.edgecolor": theme["muted"],
        "grid.color": theme["grid"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "patch.edgecolor": theme["surface"],
    })
    return theme


def save(fig, name, theme_name):
    fig.tight_layout()
    suffix = "" if theme_name == "light" else "-dark"
    fig.savefig(IMAGE_OUT / f"{name}{suffix}.png")
    plt.close(fig)


def plot_ocr_cer(boxes, theme_name):
    """Histogram of the CER of each box of the example OCR, the advert page stacked on top."""
    theme = use_theme(theme_name)
    data = pd.DataFrame({
        "cer": [min(b["cer"], 0.999) for b in boxes],
        "page": ["small-print advert page" if b["id"].startswith(ADVERT_PAGE) else "text boxes"
                 for b in boxes],
    })
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.histplot(data, x="cer", hue="page", hue_order=["text boxes", "small-print advert page"],
                 multiple="stack", binwidth=0.025, binrange=(0, 1), alpha=1, linewidth=1.5,
                 ax=ax)
    median = statistics.median(b["cer"] for b in boxes)
    ax.axvline(median, color=theme["muted"], lw=1, ls=(0, (4, 3)))
    ax.annotate(f"median {median:.1%}", (median, ax.get_ylim()[1] * 0.92), xytext=(6, 0),
                textcoords="offset points", fontsize=10)
    ax.set(xlim=(0, 1), xlabel="CER of the Tesseract OCR", ylabel="Text boxes")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    sns.move_legend(ax, "upper right", title=None, fontsize=9.5)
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
    """
    The corrector runs in corrector_results.csv, one per system, each with a row per text box
    holding its scores before (the OCR's) and after correction.
    """
    if not RESULTS.exists():
        return []
    with open(RESULTS, newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    ocr = {r["box"]: r for r in table if r["system"] == "Tesseract OCR"}
    runs = {}
    for r in table:
        if r["system"] == "Tesseract OCR":
            continue
        before = ocr[r["box"]]
        runs.setdefault(r["system"], []).append({
            "id": r["box"],
            "cer_before": float(before["cer"]), "cer_after": float(r["cer"]),
            "wer_before": float(before["wer"]), "wer_after": float(r["wer"]),
            "norm_cer_before": float(before["cer_normalised"]), "norm_cer_after": float(r["cer_normalised"]),
            "norm_wer_before": float(before["wer_normalised"]), "norm_wer_after": float(r["wer_normalised"]),
        })
    return [{"label": system, "rows": rows} for system, rows in runs.items()]


def results_table(runs):
    """
    The median box's CER and WER for the OCR and each model, normalised (lower case, one form
    of each quote and dash, repeated marks counted once; see the example's
    `common.normalise`), and how much lower each is than the OCR's. Medians, because a few
    corrections that ramble on have error rates far above 100%.
    """
    def median(rows, key):
        return statistics.median(r[key] for r in rows)

    def reduction(after, before):
        return f"{1 - after / before:.0%}".replace("-", "−")

    ocr = runs[0]["rows"]
    ocr_cer, ocr_wer = median(ocr, "norm_cer_before"), median(ocr, "norm_wer_before")
    rows = [
        "| | CER | CER reduction | WER | WER reduction | Boxes improved |",
        "|---|---|---|---|---|---|",
        f"| Tesseract OCR | {ocr_cer:.1%} | | {ocr_wer:.1%} | | |",
    ]
    for run in runs:
        cer, wer = median(run["rows"], "norm_cer_after"), median(run["rows"], "norm_wer_after")
        improved = sum(r["norm_cer_after"] < r["norm_cer_before"] for r in run["rows"]) / len(run["rows"])
        rows.append(f"| {run['label']} | {cer:.1%} | {reduction(cer, ocr_cer)} | {wer:.1%} | "
                    f"{reduction(wer, ocr_wer)} | {improved:.0%} |")
    return "\n".join(rows)


def plot_results(runs, theme_name):
    """
    Bar chart of the median normalised CER over the text boxes: the OCR, then for each model
    size the base, fine-tuned and fine-tuned-with-junk models.
    """
    theme = use_theme(theme_name)
    stages = ["base", "fine-tuned", "fine-tuned with junk"]
    ocr_label = "Tesseract OCR"
    ocr = statistics.median(r["norm_cer_before"] for r in runs[0]["rows"])
    data = pd.DataFrame([
        {"model": run["label"].split(" ")[0], "stage": run["label"].split(" ", 1)[1],
         "cer": statistics.median(r["norm_cer_after"] for r in run["rows"])}
        for run in runs
    ])
    order = [ocr_label, *data["model"].unique()]
    width = 0.8 / len(stages)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    sns.barplot(pd.DataFrame({"model": [ocr_label], "cer": [ocr]}), x="model", y="cer",
                order=order, color=theme["muted"], width=width, linewidth=1.5, saturation=1, ax=ax)
    sns.barplot(data, x="model", y="cer", hue="stage", order=order, hue_order=stages,
                linewidth=1.5, saturation=1, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt=lambda v: f"{v:.1%}", padding=3, fontsize=9)
    ax.axhline(ocr, color=theme["muted"], lw=1, ls="--", zorder=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set(xlabel="", ylabel="Median CER over the text boxes (normalised)")
    ax.grid(False, axis="x")
    sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, title=None,
                    fontsize=10)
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
        # The plot is linked from the page itself: a link in a snippet would be resolved
        # from docs/generated/
        (TEXT_OUT / "corrector_results.md").write_text(results_table(runs) + "\n")
    else:
        (TEXT_OUT / "corrector_results.md").write_text(
            "*No results yet: add `evaluate_corrector.py` output to `docs/data/corrector_results.csv` with `collect_results.py`.*\n"
        )

    (TEXT_OUT / "accuracy.md").write_text(accuracy_table(tables) + "\n")
    (TEXT_OUT / "examples.md").write_text(examples(tables) + "\n")
    (TEXT_OUT / "index_example.md").write_text(index_example(tables) + "\n")
    print(f"Wrote figures to {IMAGE_OUT} and tables to {TEXT_OUT}")


if __name__ == "__main__":
    main()
