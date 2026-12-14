"""
Learn where OCR junk appears and what it looks like, and add it to text.

Junk is the run of marks an OCR engine reads from things on the page that are not text:
specks, rules, the edge of the next column, a smudge. It is separate from the character
errors that [CorruptionEngine][scrambledtext.CorruptionEngine] makes, and is learned and
added by a second pass, so the two compose: corrupt the text, then add junk.

**Defined.** In a character-aligned (ground truth, OCR) pair, junk is a run of OCR
characters with nothing behind them in the ground truth (an insertion run) that has at least
`JUNK_MIN_CHARS` characters other than spaces, at most half of them letters: `. : ' ,`,
`I |!` or `^ ... I`, not the word fragments and stray words that an insertion run otherwise
holds.

**Learned.** [JunkDistributions][scrambledtext.JunkDistributions] reads aligned lines and
counts how often a run of junk starts a line, ends one, or sits between two words, and
learns the runs themselves: their length, their first character, and which character
follows which (a first-order Markov chain).

**Added.** [JunkInserter][scrambledtext.JunkInserter] goes through text line by line and
adds runs at those rates, drawn from that chain, each separated from the text by a space.

Example:
    ```python
    from scrambledtext import CorruptionEngine, JunkInserter, load_example_distribs, load_example_junk

    engine = CorruptionEngine.from_distributions(load_example_distribs(), seed=1)
    junk = JunkInserter(load_example_junk(), strength=3, seed=1)
    ocr, wer, cer, effective_cer = engine.corrupt_text("A line of text\\nand another line")
    ocr = junk.insert(ocr)
    ```
"""
from __future__ import annotations

import collections
import json
import os
import random
from collections.abc import Iterable, Mapping
from importlib import resources

JUNK_MIN_CHARS = 3
"""The fewest characters other than spaces in a run of junk."""
JUNK_FORMAT_VERSION = 1
EXAMPLE_JUNK_FILE = "junk_distribs.json"
PLACES = ("start", "end", "middle")


def is_junk(run: str) -> bool:
    """
    Whether an insertion run is junk: at least `JUNK_MIN_CHARS` characters other than
    spaces, at most half of them letters.

    Example:
        ```python
        assert is_junk(" ^ ... I") and not is_junk("prove")
        ```
    """
    chars = [c for c in run if not c.isspace()]
    return len(chars) >= JUNK_MIN_CHARS and sum(c.isalpha() for c in chars) <= len(chars) / 2


def _insertion_runs(aligned_gt, aligned_ocr, gap_char):
    """The (start, end) of each run of OCR characters aligned to gaps, as slices."""
    if len(aligned_gt) != len(aligned_ocr):
        raise ValueError("The aligned texts must be the same length")
    runs, i = [], 0
    while i < len(aligned_gt):
        if aligned_gt[i] != gap_char:
            i += 1
            continue
        start = i
        while i < len(aligned_gt) and aligned_gt[i] == gap_char:
            i += 1
        runs.append((start, i))
    return runs


def find_junk(aligned_gt: str, aligned_ocr: str, gap_char: str = "@") -> list[tuple[int, int]]:
    """
    Find the runs of junk in a character-aligned pair, as made by
    [align_texts][scrambledtext.align_texts].

    Returns:
        The `(start, end)` of each run, as slices of the aligned strings. Spaces at either
            end of an insertion run are left out of it.
    """
    runs = []
    for start, end in _insertion_runs(aligned_gt, aligned_ocr, gap_char):
        run = aligned_ocr[start:end]
        if is_junk(run):
            lead = len(run) - len(run.lstrip())
            runs.append((start + lead, start + len(run.rstrip())))
    return runs


def strip_junk(aligned_gt: str, aligned_ocr: str, gap_char: str = "@") -> tuple[str, str]:
    """
    Remove the runs of junk from a character-aligned pair, with the spaces around them that
    are part of the same insertion run, so that the character tables are learned from what
    is left.
    """
    keep = [True] * len(aligned_gt)
    for start, end in _insertion_runs(aligned_gt, aligned_ocr, gap_char):
        if is_junk(aligned_ocr[start:end]):
            keep[start:end] = [False] * (end - start)
    return (
        "".join(c for c, k in zip(aligned_gt, keep) if k),
        "".join(c for c, k in zip(aligned_ocr, keep) if k),
    )


class JunkDistributions:
    """
    Learn junk from character-aligned lines: how often it appears at the start of a line,
    at its end and between two words, and what the runs look like.

    Each pair should be one line, aligned with [align_texts][scrambledtext.align_texts]:
    "start" and "end" are counted per line, so a whole aligned page would be counted as one
    line.

    Attributes:
        lines: The number of lines read.
        word_gaps: The number of gaps between two words of the OCR, junk left out.
        places: The number of runs at the `start` and `end` of a line and in the `middle`.
        lengths: The number of runs of each length, in characters.
        first: How often each character starts a run.
        transitions: For each character, how often each character follows it in a run.

    Example:
        ```python
        from scrambledtext import JunkDistributions, align_texts

        pairs = [("The cat sat.", "The cat sat. . : ,"), ("On the mat.", "On the mat.")]
        junk = JunkDistributions(align_texts(gt, ocr, gap_char="@") for gt, ocr in pairs)
        print(junk.rates())  # {'start': 0.0, 'end': 0.5, 'middle': 0.0}
        ```
    """

    def __init__(self, aligned_pairs: Iterable[tuple[str, str]] = (), gap_char: str = "@") -> None:
        self.gap_char = gap_char
        self.lines = 0
        self.word_gaps = 0
        self.places: collections.Counter = collections.Counter()
        self.lengths: collections.Counter = collections.Counter()
        self.first: collections.Counter = collections.Counter()
        self.transitions: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for aligned_gt, aligned_ocr in aligned_pairs:
            self.update(aligned_gt, aligned_ocr)

    def update(self, aligned_gt: str, aligned_ocr: str) -> None:
        """Count the junk in one aligned line."""
        runs = find_junk(aligned_gt, aligned_ocr, self.gap_char)
        self.lines += 1
        _, clean_ocr = strip_junk(aligned_gt, aligned_ocr, self.gap_char)
        self.word_gaps += max(0, len(clean_ocr.replace(self.gap_char, "").split()) - 1)
        for start, end in runs:
            before = aligned_ocr[:start].replace(self.gap_char, "").strip()
            after = aligned_ocr[end:].replace(self.gap_char, "").strip()
            self.places["start" if not before else "end" if not after else "middle"] += 1
            run = aligned_ocr[start:end].replace(self.gap_char, "")
            self.lengths[len(run)] += 1
            self.first[run[0]] += 1
            for a, b in zip(run, run[1:]):
                self.transitions[a][b] += 1

    def rates(self) -> dict[str, float]:
        """
        The chance of a run of junk: at the `start` of a line, at its `end`, and in the
        `middle`, per gap between two words.
        """
        return {
            "start": self.places["start"] / self.lines if self.lines else 0.0,
            "end": self.places["end"] / self.lines if self.lines else 0.0,
            "middle": self.places["middle"] / self.word_gaps if self.word_gaps else 0.0,
        }

    def to_dict(self) -> dict:
        """The counts, as saved by `save_to_json`."""
        return {
            "format_version": JUNK_FORMAT_VERSION,
            "lines": self.lines,
            "word_gaps": self.word_gaps,
            "places": {p: self.places[p] for p in PLACES},
            "lengths": {str(k): v for k, v in sorted(self.lengths.items())},
            "first": dict(self.first.most_common()),
            "transitions": {a: dict(c.most_common()) for a, c in sorted(self.transitions.items())},
        }

    def save_to_json(self, file_path: str | os.PathLike) -> None:
        """Save the counts to a JSON file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def from_dict(cls, data: Mapping) -> JunkDistributions:
        """Make a `JunkDistributions` from counts saved by `to_dict`."""
        if data.get("format_version") != JUNK_FORMAT_VERSION:
            raise ValueError(f"Unsupported junk table format: {data.get('format_version')!r}")
        junk = cls()
        junk.lines, junk.word_gaps = data["lines"], data["word_gaps"]
        junk.places.update(data["places"])
        junk.lengths.update({int(k): v for k, v in data["lengths"].items()})
        junk.first.update(data["first"])
        for a, row in data["transitions"].items():
            junk.transitions[a].update(row)
        return junk

    @classmethod
    def load_from_json(cls, file_path: str | os.PathLike) -> JunkDistributions:
        """Load counts saved by `save_to_json`."""
        with open(file_path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def load_example_junk() -> JunkDistributions:
    """
    Load the bundled junk table, learnt from the same OverProof datasets as the bundled
    corruption tables (see [load_example_distribs][scrambledtext.load_example_distribs]).
    """
    text = resources.files("scrambledtext").joinpath(EXAMPLE_JUNK_FILE).read_text(encoding="utf-8")
    return JunkDistributions.from_dict(json.loads(text))


class JunkInserter:
    """
    Add runs of junk to text, line by line, at the rates learnt by a
    [JunkDistributions][scrambledtext.JunkDistributions].

    A run is drawn from the learnt chain: its length from the lengths seen, its first
    character from the first characters seen, and each next character from those seen after
    the one before, mixed with the overall character frequencies (`backoff`), as a few
    hundred runs do not show every pair. Each run is set off from the text by a space.

    Args:
        distributions: The learnt junk, or a dict of its counts.
        strength: Multiplies the learnt rates. The bundled table is learnt from fairly clean
            newspaper OCR; noisier sources have more junk.
        backoff: The weight of the overall character frequencies when drawing the next
            character of a run.
        seed: A seed for the random number generator, for repeatable output.
    """

    def __init__(
        self,
        distributions: JunkDistributions | Mapping,
        strength: float = 1.0,
        backoff: float = 0.3,
        seed: int | None = None,
    ) -> None:
        if not isinstance(distributions, JunkDistributions):
            distributions = JunkDistributions.from_dict(distributions)
        if strength < 0 or not 0 <= backoff <= 1:
            raise ValueError("strength must be at least 0 and backoff between 0 and 1")
        self.distributions = distributions
        self.rates = {k: min(1.0, v * strength) for k, v in distributions.rates().items()}
        self.backoff = backoff
        self.rng = random.Random(seed)
        overall: collections.Counter = collections.Counter(distributions.first)
        for row in distributions.transitions.values():
            overall.update(row)
        self._overall = overall
        if not distributions.lengths and any(self.rates.values()):
            raise ValueError("The distributions have no runs of junk to draw from")

    def _draw(self, counts: Mapping[str, int]) -> str:
        return self.rng.choices(list(counts), weights=list(counts.values()))[0]

    def sample_run(self) -> str:
        """Draw one run of junk."""
        d = self.distributions
        length = self._draw({k: v for k, v in d.lengths.items()})
        run = [self._draw(d.first)]
        while len(run) < length:
            row = d.transitions.get(run[-1])
            use_row = row and self.rng.random() >= self.backoff
            run.append(self._draw(row if use_row else self._overall))
        text = "".join(run).strip()
        return text if text else self.sample_run()

    def insert(self, text: str) -> str:
        """Add junk to each line of `text`; empty lines are left alone."""
        lines = []
        for line in text.split("\n"):
            if not line.strip():
                lines.append(line)
                continue
            words = line.split(" ")
            out = []
            for i, word in enumerate(words):
                if i and words[i - 1] and word and self.rng.random() < self.rates["middle"]:
                    out.append(self.sample_run())
                out.append(word)
            if self.rng.random() < self.rates["start"]:
                out.insert(0, self.sample_run())
            if self.rng.random() < self.rates["end"]:
                out.append(self.sample_run())
            lines.append(" ".join(out))
        return "\n".join(lines)
