"""Make the docs' generated figures and tables from the bundled tables.

Run before building the docs:

    python docs/scripts/make_figures.py

Output goes to ``docs/generated/`` and ``docs/images/generated/`` (not committed), so the
numbers and figures always show what the installed library does.
"""

from __future__ import annotations

import statistics
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scrambledtext import CorruptionEngine, load_example_distribs  # noqa: E402

DOCS = Path(__file__).resolve().parents[1]
TEXT_OUT = DOCS / "generated"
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
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
    },
    "dark": {
        "series": ["#338ced", "#e76624", "#00a888"],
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

    (TEXT_OUT / "accuracy.md").write_text(accuracy_table(tables) + "\n")
    (TEXT_OUT / "examples.md").write_text(examples(tables) + "\n")
    (TEXT_OUT / "index_example.md").write_text(index_example(tables) + "\n")
    print(f"Wrote figures to {IMAGE_OUT} and tables to {TEXT_OUT}")


if __name__ == "__main__":
    main()
