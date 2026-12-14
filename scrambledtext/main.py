"""
Learn OCR error tables from aligned text, and use them to corrupt text.

The two main classes are [ProbabilityDistributions][scrambledtext.ProbabilityDistributions],
which learns the tables from character-aligned (ground truth, OCR output) pairs, and
[CorruptionEngine][scrambledtext.CorruptionEngine], which corrupts text to a target word
error rate (WER) and character error rate (CER).

Example:
    ```python
    from scrambledtext import CorruptionEngine, load_example_distribs

    engine = CorruptionEngine.from_distributions(
        load_example_distribs(), target_wer=0.2, target_cer=0.05, seed=42
    )
    corrupted_text, actual_wer, actual_cer, effective_cer = engine.corrupt_text(
        "Your sample text here"
    )
    ```
"""
from __future__ import annotations

import collections
import gzip
import os
import re
import random
import math
import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from importlib import resources

from rapidfuzz.distance import Levenshtein as _Levenshtein

ProbRow = dict[str, float]
"""A row of the conditional table: `correct`, `substitute`, `delete` and `insert` probabilities."""
ConditionalTable = dict[str, ProbRow]
"""The conditional table: one row per character, plus `default`."""
DistributionTable = dict[str, dict[str, float]]
"""A substitution or insertion table: a distribution over output characters for each character, plus `default`."""

_NO_ERRORS = {"correct": 1.0, "substitute": 0.0, "delete": 0.0, "insert": 0.0}

__all__ = [
    "load_example_distribs",
    "load_example_ocr",
    "ProbabilityDistributions",
    "CharacterCorruptionEngine",
    "CorruptionEngine",
    "levenshtein",
    "align_texts",
    "character_error_rate",
    "word_error_rate",
    "scale_error_probs",
    "MAX_ERROR_RATE",
    "DEFAULT_PROTECTED_CHARS",
    "frequency_weighted_defaults",
]

EXAMPLE_DISTRIBS_FILE = "corruption_distribs.json"
EXAMPLE_OCR_FILE = "example_ocr.json.gz"
FORMAT_VERSION = 2

DEFAULT_PROTECTED_CHARS = frozenset("\n\r\t")
"""Characters that are never corrupted by default. The bundled tables come from
line-aligned text, so they have no statistics for line breaks or tabs."""


def _normalise(weights):
    total = sum(weights.values())
    return {k: v / total for k, v in sorted(weights.items())} if total > 0 else {}


def frequency_weighted_defaults(
    character_distribution: dict[str, float],
    conditional: ConditionalTable,
    substitutions: DistributionTable,
    insertions: DistributionTable,
) -> tuple[ProbRow, dict[str, float], dict[str, float]]:
    """
    Compute 'default' table entries, weighting each character by how often it occurs.

    Existing 'default' entries are ignored.

    Args:
        character_distribution: How often each ground truth character occurs, as fractions.
        conditional: The correct, substitute, delete and insert probabilities for each character.
        substitutions: The substitution distribution for each character.
        insertions: The insertion distribution for each character.

    Returns:
        The default conditional row, the default substitution distribution and the default
            insertion distribution. The conditional row is the frequency-weighted average of
            the (normalised) rows, so an unseen character has the error rate of an average
            character. The substitution and insertion distributions are those of all
            substituted-in characters and of all characters inserted after ground truth
            characters.
    """
    pooled = {"correct": 0.0, "substitute": 0.0, "delete": 0.0, "insert": 0.0}
    sub_weights = collections.defaultdict(float)
    ins_weights = collections.defaultdict(float)
    for char, freq in character_distribution.items():
        row = conditional.get(char)
        if char == "default" or row is None:
            continue
        total = sum(row.values())
        if total <= 0:
            continue
        for key in pooled:
            pooled[key] += freq * row[key] / total
        for out, p in substitutions.get(char, {}).items():
            sub_weights[out] += freq * row["substitute"] / total * p
        for out, p in insertions.get(char, {}).items():
            ins_weights[out] += freq * row["insert"] / total * p

    default_conditional = _normalise(pooled) or dict(_NO_ERRORS)
    default_conditional = {k: default_conditional.get(k, 0.0) for k in _NO_ERRORS}
    fallback = _normalise(
        {c: p for c, p in character_distribution.items() if c != "default"}
    )
    return (
        default_conditional,
        _normalise(sub_weights) or fallback,
        _normalise(ins_weights) or fallback,
    )


def load_example_distribs() -> dict:
    """
    Load the bundled corruption tables.

    The tables were learnt from English archival newspapers: OverProof evaluation datasets
    2 and 3 (the Sydney Morning Herald, 1843 to 1954, and US newspapers from Chronicling
    America, 1871 to 1922), with `scripts/build_tables.py`.

    Returns:
        A dict with the keys `character_distribution`, `conditional`, `substitutions` and
            `insertions`, ready for
            [CorruptionEngine.from_distributions][scrambledtext.CorruptionEngine.from_distributions].
    """
    json_text = (
        resources.files("scrambledtext")
        .joinpath(EXAMPLE_DISTRIBS_FILE)
        .read_text(encoding="utf-8")
    )
    return json.loads(json_text)


def load_example_ocr() -> list[dict]:
    """
    Load the bundled example of real OCR: Tesseract output with its human transcription.

    The 358 text boxes come from pages of 19th-century periodicals in the Nineteenth-Century
    Serials Edition (NCSE). The ground truth is the NCSE v2 transcription (CC BY 4.0; Bourne,
    *Reading the unreadable*, Digital Scholarship in the Humanities 41(1), 2026,
    https://doi.org/10.1093/llc/fqaf151), with its line breaks; the OCR is Tesseract 5.3.4 (`--psm 6 -l eng`) run over the same crops.
    Every box is included, even a page of small-print adverts that Tesseract cannot read.
    The boxes vary in length, up to about 4,600 characters.

    Use it to test an OCR corrector on real OCR output, or to learn tables for Tesseract
    with [align_texts][scrambledtext.align_texts].

    Returns:
        One dict per text box, with the keys `id`, `publication` (the NCSE title code),
            `date`, `page`, `ground_truth`, `ocr`, and the `cer` and `wer` of the OCR
            (measured with runs of whitespace collapsed).

    Example:
        ```python
        boxes = load_example_ocr()
        print(boxes[0]["ground_truth"][:80])
        print(boxes[0]["ocr"][:80])
        ```
    """
    with resources.files("scrambledtext").joinpath(EXAMPLE_OCR_FILE).open("rb") as f:
        return json.loads(gzip.decompress(f.read()).decode("utf-8"))["rows"]


class ProbabilityDistributions:
    """
    Learn OCR error tables from character-aligned text.

    Each aligned pair is a ground truth string and its OCR output, of equal length, with
    `gap_char` marking where a character is missing from one of them. From the pairs the
    class learns, for each character, how likely it is to be read correctly, substituted,
    deleted, or followed by inserted characters, and what it is replaced by or followed by.

    Args:
        aligned_texts: Character-aligned (ground truth, noisy) pairs. Each pair must have the
            same length, with `gap_char` marking positions where a character is missing: a
            deletion in the noisy text, or an insertion in the ground truth.
        gap_char: The character used to mark alignment gaps. Choose one that does not occur
            in the real text.

    Raises:
        ValueError: If `aligned_texts` is empty, a pair has unequal lengths, or the pairs
            contain no ground truth characters.

    Attributes:
        character_distribution: How often each ground truth character occurs, as fractions.
        conditional: For each character, the probabilities that it is read correctly
            (`correct`), substituted (`substitute`), deleted (`delete`), or kept with a run
            of insertions after it (`insert`). Each row sums to 1. Includes a `default` row
            for unseen characters.
        substitutions: For each character, the distribution of characters it is misread as.
        insertions: For each character of the noisy text, the distribution of characters
            inserted after it.
        gap_char: The alignment gap character.

    To load saved tables instead, use
    [load_from_json][scrambledtext.ProbabilityDistributions.load_from_json] or
    [load_example][scrambledtext.ProbabilityDistributions.load_example].

    Example:
        ```python
        probs = ProbabilityDistributions([
            ("This is a sample.", "Th1s iz a sampl3."),
            ("Another example.", "An0ther examp1e@"),  # the final '.' was deleted
        ])
        probs.save_to_json("probabilities.json")
        ```
    """

    def __init__(
        self, aligned_texts: Iterable[tuple[str, str]], gap_char: str = "@"
    ) -> None:
        aligned_texts = list(aligned_texts) if aligned_texts is not None else []
        if not aligned_texts:
            raise ValueError(
                "ProbabilityDistributions needs at least one aligned text pair. "
                "To load saved tables, use ProbabilityDistributions.load_from_json "
                "or ProbabilityDistributions.load_example."
            )
        self.gap_char = gap_char

        self.initialize_counters()

        # Update counts for all aligned text pairs
        for gt, noise in aligned_texts:
            self.update_counts(gt, noise)

        # After updating counts, calculate the character distribution and conditional probabilities
        self.character_distribution = self.calculate_character_distribution()
        self.conditional = self.calculate_conditional_probs()
        self.substitutions, self.insertions = (
            self.generate_substitution_insertion_tables()
        )

        # Add default values to the probability tables
        self.add_default_values()

    def initialize_counters(self) -> None:
        """Create empty counters for the statistics learned from aligned text."""
        nested = lambda: collections.defaultdict(lambda: collections.defaultdict(int))
        self.character_counts = collections.defaultdict(int)
        self.deletion_counts = collections.defaultdict(int)
        self.substitution_counts = nested()
        # Insertion runs that start after a correctly read ground truth character
        self.insertion_run_counts = collections.defaultdict(int)
        # Inserted characters, keyed by the previous character in the noisy text
        self.insertion_counts = nested()
        # How often each character is inserted, for the default insertion distribution
        self.inserted_counts = collections.defaultdict(int)

    def update_counts(self, gt: str, noise: str) -> None:
        """
        Update the counts from one aligned (ground truth, noisy) pair.

        Each ground truth character has exactly one outcome: correct, substituted or deleted. A
        correct character can also be followed by a run of inserted characters, which counts
        once, as an insertion, towards that character. So every character's correct,
        substitute, delete and insert probabilities sum to 1, matching the corruption process.

        Inserted characters are recorded against the previous character in the noisy text,
        which is how the engine looks them up. Runs that follow a substitution, a deletion or
        the start of the line add to the insertion table, but not to any character's insertion
        probability.

        Args:
            gt: The ground truth string, with `gap_char` where the noisy text has an insertion.
            noise: The noisy string, with `gap_char` where a character was deleted.

        Raises:
            ValueError: If the two strings have different lengths.
        """
        gap = getattr(self, "gap_char", "@")
        if len(gt) != len(noise):
            raise ValueError(
                "Aligned text pairs must have the same length "
                f"(got {len(gt)} and {len(noise)}). Use gap_char "
                f"{gap!r} to mark alignment gaps."
            )

        # Drop gap-against-gap positions, where nothing was observed
        pairs = [(g, n) for g, n in zip(gt, noise) if not (g == gap and n == gap)]

        last_gt_char = None  # Last ground truth character
        last_outcome = None  # Its outcome: "correct", "substitute" or "delete"
        last_output = None  # Last character written to the noisy text
        in_run = False

        for gt_char, noise_char in pairs:
            if gt_char == gap:  # Insertion
                if not in_run and last_outcome == "correct":
                    self.insertion_run_counts[last_gt_char] += 1
                in_run = True
                if last_output is not None:
                    self.insertion_counts[last_output][noise_char] += 1
                self.inserted_counts[noise_char] += 1
                last_output = noise_char
                continue

            in_run = False
            self.character_counts[gt_char] += 1
            last_gt_char = gt_char

            if noise_char == gap:  # Deletion
                self.deletion_counts[gt_char] += 1
                last_outcome = "delete"
            elif gt_char != noise_char:  # Substitution
                self.substitution_counts[gt_char][noise_char] += 1
                last_outcome = "substitute"
                last_output = noise_char
            else:  # Correct
                last_outcome = "correct"
                last_output = noise_char

    def calculate_character_distribution(self) -> dict[str, float]:
        """
        Return how often each ground truth character occurs, as fractions.

        Raises:
            ValueError: If no ground truth characters have been counted.
        """
        total_characters = sum(self.character_counts.values())
        if total_characters == 0:
            raise ValueError("The aligned texts contain no ground truth characters.")
        character_distribution = {
            char: count / total_characters
            for char, count in sorted(self.character_counts.items())
        }
        return character_distribution

    def calculate_conditional_probs(self) -> ConditionalTable:
        """
        Return the correct, substitute, delete and insert probabilities for each character.

        Each probability is a count divided by the number of times the character occurs. The
        insertion probability counts runs of insertions, not inserted characters.
        """
        conditional = {}

        for char in sorted(self.character_counts):
            total_count = self.character_counts[char]

            # Calculate individual probabilities for this character
            delete_prob = (
                self.deletion_counts[char] / total_count
                if char in self.deletion_counts
                else 0
            )
            substitute_prob = (
                sum(self.substitution_counts[char].values()) / total_count
                if char in self.substitution_counts
                else 0
            )
            insert_prob = self.insertion_run_counts.get(char, 0) / total_count

            # Correct probability is what's left after deletions, substitutions and insertions.
            # The outcomes partition the character's occurrences, so this is never negative;
            # max() only guards against rounding.
            correct_prob = max(0.0, 1 - (delete_prob + substitute_prob + insert_prob))

            conditional[char] = {
                "correct": correct_prob,
                "substitute": substitute_prob,
                "delete": delete_prob,
                "insert": insert_prob,
            }

        return conditional

    def generate_substitution_insertion_tables(
        self,
    ) -> tuple[DistributionTable, DistributionTable]:
        """
        Build the substitution and insertion tables from the counts.

        Returns:
            The substitution and insertion tables.
        """
        substitutions = {}
        insertions = {}

        for char in sorted(self.substitution_counts):
            total_subs = sum(self.substitution_counts[char].values())
            substitutions[char] = {
                sub_char: count / total_subs
                for sub_char, count in sorted(self.substitution_counts[char].items())
            }

        for char in sorted(self.insertion_counts):
            total_ins = sum(self.insertion_counts[char].values())
            insertions[char] = {
                ins_char: count / total_ins
                for ins_char, count in sorted(self.insertion_counts[char].items())
            }

        return substitutions, insertions

    def add_default_values(self) -> None:
        """
        Add `default` entries, used for characters that are not in the tables.

        The defaults are weighted by how often each character occurs, so an unseen character
        behaves like an average character of the training text (see
        [frequency_weighted_defaults][scrambledtext.frequency_weighted_defaults]). When the
        insertion counts are available, the default insertion distribution is the pooled
        distribution of every inserted character.
        """
        conditional, substitution, insertion = frequency_weighted_defaults(
            self.character_distribution,
            self.conditional,
            self.substitutions,
            self.insertions,
        )
        total_inserted = sum(self.inserted_counts.values())
        if total_inserted:
            insertion = {
                char: count / total_inserted
                for char, count in sorted(self.inserted_counts.items())
            }
        self.conditional["default"] = conditional
        self.substitutions["default"] = substitution
        self.insertions["default"] = insertion

    def calculate_joint_probabilities(self) -> ProbRow:
        """Return the overall probability of each outcome, weighting each character by how often it occurs."""
        joint_probs = {"correct": 0.0, "substitute": 0.0, "delete": 0.0, "insert": 0.0}

        # Calculate joint probabilities
        for char, cond_prob in self.conditional.items():
            if char in self.character_distribution:
                char_prob = self.character_distribution[char]
                joint_probs["correct"] += cond_prob["correct"] * char_prob
                joint_probs["substitute"] += cond_prob["substitute"] * char_prob
                joint_probs["delete"] += cond_prob["delete"] * char_prob
                joint_probs["insert"] += cond_prob["insert"] * char_prob

        return joint_probs

    def save_to_json(self, file_path: str | os.PathLike) -> None:
        """
        Save the tables to a JSON file, in format version 2.

        Args:
            file_path: Where to write the file.
        """
        data = {
            "character_distribution": self.character_distribution,
            "conditional": self.conditional,
            "substitutions": self.substitutions,
            "insertions": self.insertions,
            "gap_char": getattr(self, "gap_char", "@"),
            "format_version": FORMAT_VERSION,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load_from_json(cls, file_path: str | os.PathLike) -> ProbabilityDistributions:
        """
        Load tables saved by [save_to_json][scrambledtext.ProbabilityDistributions.save_to_json].

        Files from earlier versions also load, including the bundled tables.

        Args:
            file_path: The JSON file to read.

        Returns:
            The loaded tables. The raw counts are empty.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls._from_dict(data)

    @classmethod
    def load_example(cls) -> ProbabilityDistributions:
        """Return the bundled example tables (see [load_example_distribs][scrambledtext.load_example_distribs])."""
        return cls._from_dict(load_example_distribs())

    @classmethod
    def _from_dict(cls, data):
        # Create a new instance of the class without processing aligned_texts
        instance = cls.__new__(cls)
        instance.gap_char = data.get("gap_char", "@")

        # Initialize the counters (this is necessary to avoid uninitialized attributes)
        instance.initialize_counters()

        # Load the data into the instance
        instance.character_distribution = data["character_distribution"]
        instance.conditional = data["conditional"]
        instance.substitutions = data["substitutions"]
        instance.insertions = data["insertions"]

        # Add default values if they are not present in the loaded data
        if "default" not in instance.conditional:
            instance.add_default_values()

        return instance


MAX_ERROR_RATE = 0.99
"""Upper limit on any character's total error probability once scaled. Keeping it
below 1 guarantees that insertion chains end."""

_ACTIONS = ("Correct", "Substituted", "Deleted", "Inserted")


def _insert_share(probs):
    """The insertion probability as a share of the row, capped at MAX_ERROR_RATE."""
    total = probs["correct"] + probs["substitute"] + probs["delete"] + probs["insert"]
    return min(probs["insert"] / total, MAX_ERROR_RATE) if total > 0 else 0.0


def levenshtein(a: Sequence, b: Sequence) -> int:
    """
    Return the Levenshtein (edit) distance between two sequences.

    Works on any sequences, so it gives the character distance for strings and the word
    distance for lists of words.

    Args:
        a: The first sequence.
        b: The second sequence.

    Returns:
        The smallest number of insertions, deletions and substitutions that turns `a` into `b`.

    Example:
        ```python
        levenshtein("kitten", "sitting")                       # 3
        levenshtein("the cat sat".split(), "the bat".split())  # 2
        ```
    """
    return _Levenshtein.distance(a, b)


def align_texts(reference: str, hypothesis: str, gap_char: str = "@") -> tuple[str, str]:
    """
    Align two texts character by character, for
    [ProbabilityDistributions][scrambledtext.ProbabilityDistributions].

    The texts are aligned with a minimum edit distance (Levenshtein) alignment, using
    [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz). Both returned strings have the same
    length: `gap_char` fills the hypothesis where a character was deleted, and the reference
    where one was inserted. Whole pages can be aligned as well as single lines.

    When several alignments have the same edit distance, one is chosen by a fixed rule: for
    example, `rn` read as `m` may come out as `r` substituted and `n` deleted, rather than
    the other way round.

    Args:
        reference: The ground truth text.
        hypothesis: The OCR output for the same text.
        gap_char: A single character, absent from both texts, that marks the gaps.

    Returns:
        The aligned reference and hypothesis.

    Raises:
        ValueError: If `gap_char` is not a single character, or occurs in either text.

    Example:
        ```python
        align_texts("Hello world", "He1lo, world")  # ('Hello@ world', 'He1lo, world')
        ```
    """
    if len(gap_char) != 1:
        raise ValueError(f"gap_char must be a single character, got {gap_char!r}")
    if gap_char in reference or gap_char in hypothesis:
        raise ValueError(
            f"gap_char {gap_char!r} occurs in the text; choose a character that does not, "
            "and pass the same gap_char to ProbabilityDistributions"
        )
    ref_parts, hyp_parts = [], []
    for op in _Levenshtein.opcodes(reference, hypothesis):
        ref = reference[op.src_start : op.src_end]
        hyp = hypothesis[op.dest_start : op.dest_end]
        if op.tag == "delete":
            hyp = gap_char * len(ref)
        elif op.tag == "insert":
            ref = gap_char * len(hyp)
        ref_parts.append(ref)
        hyp_parts.append(hyp)
    return "".join(ref_parts), "".join(hyp_parts)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """
    Return the character error rate (CER) of `hypothesis` against `reference`.

    Args:
        reference: The correct text.
        hypothesis: The text to score.

    Returns:
        The edit distance divided by the length of `reference`, or 0 if `reference` is empty.
    """
    return levenshtein(reference, hypothesis) / len(reference) if reference else 0.0


def word_error_rate(reference: str, hypothesis: str) -> float:
    """
    Return the word error rate (WER) of `hypothesis` against `reference`.

    Words are split on whitespace.

    Args:
        reference: The correct text.
        hypothesis: The text to score.

    Returns:
        The word-level edit distance divided by the number of words in `reference`, or 0 if
            `reference` has no words.
    """
    ref_words, hyp_words = reference.split(), hypothesis.split()
    return levenshtein(ref_words, hyp_words) / len(ref_words) if ref_words else 0.0


def scale_error_probs(
    probs: ProbRow, scale: float, max_error_rate: float = MAX_ERROR_RATE
) -> ProbRow:
    """
    Scale one character's error probabilities by a common factor.

    The row is first normalised so its four values sum to 1. The total error probability
    (substitute + delete + insert) is then multiplied by `scale` and capped at
    `max_error_rate`. The split between the three error types is kept, so characters keep
    their learned error rates relative to each other.

    Args:
        probs: A row with the keys `correct`, `substitute`, `delete` and `insert`.
        scale: Non-negative factor applied to the total error probability.
        max_error_rate: Upper limit on the total error probability.

    Returns:
        A new row with the same keys, summing to 1.
    """
    errors = probs["substitute"] + probs["delete"] + probs["insert"]
    total = probs["correct"] + errors
    if errors <= 0 or total <= 0:
        return dict(_NO_ERRORS)
    error_rate = errors / total
    new_error_rate = min(max_error_rate, error_rate * scale)
    factor = new_error_rate / errors
    return {
        "correct": 1 - new_error_rate,
        "substitute": probs["substitute"] * factor,
        "delete": probs["delete"] * factor,
        "insert": probs["insert"] * factor,
    }


def _check_tables(conditional_probs, substitution_table, insertion_table):
    for name, table in [
        ("conditional_probs", conditional_probs),
        ("substitution_table", substitution_table),
        ("insertion_table", insertion_table),
    ]:
        if "default" not in table:
            raise ValueError(f"{name} must include a 'default' entry")


class Character:
    """One character passing through the corruption process."""
    def __init__(self, char: str) -> None:
        self.original = char
        self.current = char
        self.state = "Correct"
        self.insertions = []


class CharacterCorruptionEngine:
    """
    Corrupt text character by character with the learned tables, without WER or CER targets.

    Each character goes through the Markov process described in the
    [guide](../how-it-works.md): it is read correctly, substituted, deleted, or kept with a
    run of inserted characters after it. Use [CorruptionEngine][scrambledtext.CorruptionEngine]
    to corrupt text to a target WER and CER.

    Args:
        conditional_probs: The `conditional` table from
            [ProbabilityDistributions][scrambledtext.ProbabilityDistributions].
        substitution_table: The `substitutions` table.
        insertion_table: The `insertions` table.
        seed: Seed or random number generator, for reproducible corruption. If omitted, a new
            unseeded generator is used.
        error_scale: If given, every character's error probability is multiplied by this
            factor (see [scale_error_probs][scrambledtext.scale_error_probs]). If omitted, the
            learned probabilities are used as they are.
        protected_chars: Characters that are passed through unchanged, with nothing inserted
            after them.

    Raises:
        ValueError: If a table has no `default` entry.
    """

    def __init__(
        self,
        conditional_probs: ConditionalTable,
        substitution_table: DistributionTable,
        insertion_table: DistributionTable,
        seed: int | random.Random | None = None,
        error_scale: float | None = None,
        protected_chars: Iterable[str] = DEFAULT_PROTECTED_CHARS,
    ) -> None:
        self.conditional_probs = conditional_probs
        self.substitution_table = substitution_table
        self.insertion_table = insertion_table
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        self.error_scale = error_scale
        self.protected_chars = frozenset(protected_chars)
        self._scaled_probs_cache = {}
        _check_tables(conditional_probs, substitution_table, insertion_table)

    def process_character(self, char: Character) -> list[str]:
        """
        Run one character through the Markov process.

        Args:
            char: The character, in its starting state.

        Returns:
            The output characters: none if it was deleted, otherwise the kept or substituted
                character followed by any inserted characters.
        """
        while True:
            if char.state == "Correct":
                char.state = self.choose_action(char.original)
                if char.state == "Correct":
                    return self.finalize(char)
            elif char.state == "Substituted":
                char.current = self.substitute(char.original)
                if self.choose_action(char.current) != "Inserted":
                    return self.finalize(char)
                char.state = "Inserted"
            elif char.state == "Deleted":
                return []
            elif char.state == "Inserted":
                # Each insertion is drawn given the character before it
                previous = char.insertions[-1] if char.insertions else char.current
                inserted = self.insert_character(previous)
                char.insertions.append(inserted)
                if not self.continues_insertion(inserted):
                    return self.finalize(char)

    def continuation_prob(self, inserted_char: str) -> float:
        """
        Return the probability that another insertion follows `inserted_char`.

        This is the inserted character's own insertion probability, P(I|x'), as a share of
        its row, capped at [MAX_ERROR_RATE][scrambledtext.MAX_ERROR_RATE] so that every
        insertion run ends.
        """
        return _insert_share(self.action_probs(inserted_char))

    def continues_insertion(self, inserted_char: str) -> bool:
        """Decide at random whether another insertion follows `inserted_char`."""
        return self.rng.random() < self.continuation_prob(inserted_char)

    def action_probs(self, char: str) -> ProbRow:
        """Return the (possibly scaled) correct, substitute, delete and insert probabilities for `char`."""
        key = char if char in self.conditional_probs else "default"
        if self.error_scale is None:
            return self.conditional_probs[key]
        probs = self._scaled_probs_cache.get(key)
        if probs is None:
            probs = scale_error_probs(self.conditional_probs[key], self.error_scale)
            self._scaled_probs_cache[key] = probs
        return probs

    def choose_action(self, char: str) -> str:
        """Draw an outcome for `char`: `"Correct"`, `"Substituted"`, `"Deleted"` or `"Inserted"`."""
        probs = self.action_probs(char)
        return self.rng.choices(
            _ACTIONS,
            weights=[
                probs["correct"],
                probs["substitute"],
                probs["delete"],
                probs["insert"],
            ],
        )[0]

    def substitute(self, char: str) -> str:
        """Draw the character that `char` is misread as."""
        sub_options = self.substitution_table.get(
            char, self.substitution_table["default"]
        )
        choices = list(sub_options.keys())
        weights = list(sub_options.values())
        return self.rng.choices(choices, weights=weights)[0]

    def insert_character(self, prev_char: str) -> str:
        """Draw a character to insert after `prev_char`."""
        insert_options = self.insertion_table.get(
            prev_char, self.insertion_table["default"]
        )
        choices = list(insert_options.keys())
        weights = list(insert_options.values())
        return self.rng.choices(choices, weights=weights)[0]

    def finalize(self, char: Character) -> list[str]:
        """Return the output characters of a character that has finished the process."""
        return [char.current] + char.insertions

    def _corrupt(self, text: str) -> str:
        corrupted_chars = []
        for char in text:
            if char in self.protected_chars:
                corrupted_chars.append(char)
            else:
                corrupted_chars.extend(self.process_character(Character(char)))
        return "".join(corrupted_chars)

    def corrupt_changing(self, text: str) -> str:
        """
        Corrupt `text` given that at least one of its non-whitespace characters has an error.

        This samples exactly from the corruption process under that condition, without
        retrying: the first error among the non-whitespace characters is drawn with the right
        probability, the non-whitespace characters before it are kept, and everything else is
        corrupted as usual (whitespace at its learned rate). So the word itself always changes.

        Args:
            text: The text to corrupt, usually one word with its trailing whitespace.

        Returns:
            The corrupted text, or `text` unchanged if none of its non-whitespace characters can
                have an error.
        """
        chars = [
            i for i, c in enumerate(text) if not (c in self.protected_chars or c.isspace())
        ]
        if not chars:
            return text
        last = chars[-1]
        positions, weights = [], []
        survive = 1.0  # Probability that every earlier character was kept
        for i in chars:
            probs = self.action_probs(text[i])
            # Whitespace inserted after the last character leaves the word as it was
            insert = probs["insert"] * (1 - self._whitespace_share(text[i]) if i == last else 1)
            error = probs["substitute"] + probs["delete"] + insert
            if error > 0:
                positions.append(i)
                weights.append(survive * error)
                survive *= 1 - error
        if not positions:
            return text

        first = self.rng.choices(positions, weights=weights)[0]
        probs = self.action_probs(text[first])
        insert = probs["insert"] * (1 - self._whitespace_share(text[first]) if first == last else 1)
        char = Character(text[first])
        char.state = self.rng.choices(
            _ACTIONS[1:],
            weights=[probs["substitute"], probs["delete"], insert],
        )[0]
        if char.state == "Inserted" and first == last:
            # The first insertion is drawn from the characters other than whitespace
            options = self.insertion_table.get(text[first], self.insertion_table["default"])
            visible = {k: v for k, v in options.items() if not k.isspace()}
            inserted = self.rng.choices(list(visible), weights=list(visible.values()))[0]
            char.insertions.append(inserted)
            if not self.continues_insertion(inserted):
                char.state = "Done"
        # Whitespace before the first error is corrupted as usual; other characters are kept
        prefix = "".join(
            self._corrupt(c) if c.isspace() else c for c in text[:first]
        )
        output = self.finalize(char) if char.state == "Done" else self.process_character(char)
        return prefix + "".join(output) + self._corrupt(text[first + 1 :])

    def _whitespace_share(self, char: str) -> float:
        """The share of insertions after `char` that are whitespace."""
        options = self.insertion_table.get(char, self.insertion_table["default"])
        total = sum(options.values())
        return sum(v for k, v in options.items() if k.isspace()) / total if total else 0.0

    def corrupt_characters(self, text: str) -> tuple[str, float]:
        """
        Corrupt every character of `text`.

        Args:
            text: The text to corrupt.

        Returns:
            The corrupted text and its CER: the Levenshtein distance from `text` divided by the
                length of `text`.
        """
        corrupted_text = self._corrupt(text)
        return corrupted_text, character_error_rate(text, corrupted_text)


class CorruptionEngine:
    """
    Corrupt text to a target word error rate (WER) and character error rate (CER).

    `target_wer` sets the fraction of words that change: that many words are chosen at
    random and each is corrupted given that it has at least one error in its non-whitespace
    characters. The engine then finds one factor to scale every character's learned error
    probability by, so that the expected number of edits in the chosen words gives
    `target_cer` over the whole text. Characters keep their learned error rates relative to
    each other. The returned WER and CER are measured with the Levenshtein distance. See the
    [WER and CER targeting guide](../targeting.md) for the details and caveats.

    The engine caches values computed from the tables the first time it uses them, so do not
    change the tables after creating it; create a new engine instead. `target_wer` and
    `target_cer` can be changed at any time.

    Args:
        conditional_probs: The `conditional` table from
            [ProbabilityDistributions][scrambledtext.ProbabilityDistributions].
        substitution_table: The `substitutions` table.
        insertion_table: The `insertions` table.
        target_wer: Target WER: the fraction of words to change.
        target_cer: Target CER over the whole text.
        seed: Seed or random number generator, for reproducible corruption.
        protected_chars: Characters that are never corrupted, by default line breaks and tabs.

    Raises:
        ValueError: If a table has no `default` entry.

    Example:
        ```python
        engine = CorruptionEngine.from_distributions(
            load_example_distribs(), target_wer=0.2, target_cer=0.05, seed=42
        )
        corrupted_text, wer, cer, effective_cer = engine.corrupt_text("Some text to corrupt.")
        ```
    """

    _GRID_SIZE = 400
    _GRID_MIN = 1e-4

    def __init__(
        self,
        conditional_probs: ConditionalTable,
        substitution_table: DistributionTable,
        insertion_table: DistributionTable,
        target_wer: float = 0.2,
        target_cer: float = 0.05,
        seed: int | random.Random | None = None,
        protected_chars: Iterable[str] = DEFAULT_PROTECTED_CHARS,
    ) -> None:
        _check_tables(conditional_probs, substitution_table, insertion_table)
        self.protected_chars = frozenset(protected_chars)
        self.conditional_probs = conditional_probs
        self.substitution_table = substitution_table
        self.insertion_table = insertion_table
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)

        self.target_wer = target_wer
        self.target_cer = target_cer
        self._grid = None
        self._expected_edits_cache = {}
        self._chain_length_cache = {}
        self._grid_probs_cache = {}

    @classmethod
    def from_distributions(
        cls, distributions: ProbabilityDistributions | dict, **kwargs: Any
    ) -> CorruptionEngine:
        """
        Create an engine from learned or loaded tables.

        Args:
            distributions: A [ProbabilityDistributions][scrambledtext.ProbabilityDistributions]
                instance, or a dict such as the one returned by
                [load_example_distribs][scrambledtext.load_example_distribs].
            **kwargs: Passed to the constructor: `target_wer`, `target_cer`, `seed`,
                `protected_chars`.

        Returns:
            The engine.
        """
        if isinstance(distributions, dict):
            tables = (
                distributions["conditional"],
                distributions["substitutions"],
                distributions["insertions"],
            )
        else:
            tables = (
                distributions.conditional,
                distributions.substitutions,
                distributions.insertions,
            )
        return cls(*tables, **kwargs)

    # --- Planning the error scale -------------------------------------------------

    def _scale_grid(self):
        """Scales to search over: 0, then log-spaced up to where every character is capped."""
        if self._grid is None:
            error_rates = []
            for probs in self.conditional_probs.values():
                errors = probs["substitute"] + probs["delete"] + probs["insert"]
                total = probs["correct"] + errors
                if errors > 0 and total > 0:
                    error_rates.append(errors / total)
            k_max = MAX_ERROR_RATE / min(error_rates) if error_rates else 1.0
            k_max = max(k_max, 1.0)
            k_min = min(self._GRID_MIN, k_max)
            n = self._GRID_SIZE
            self._grid = [0.0] + [
                k_min * (k_max / k_min) ** (i / (n - 1)) for i in range(n)
            ]
        return self._grid

    def _grid_probs(self, char, idx):
        key = (char if char in self.conditional_probs else "default", idx)
        probs = self._grid_probs_cache.get(key)
        if probs is None:
            probs = scale_error_probs(self.conditional_probs[key[0]], self._grid[idx])
            self._grid_probs_cache[key] = probs
        return probs

    def _continuation_prob(self, char, idx):
        return _insert_share(self._grid_probs(char, idx))

    def _chain_length(self, char, idx):
        """Expected number of characters inserted once an insertion chain starts after ``char``."""
        key = (char, idx)
        length = self._chain_length_cache.get(key)
        if length is None:
            row = self.insertion_table.get(char, self.insertion_table["default"])
            row_total = sum(row.values())
            # Probability that each inserted character is followed by another insertion
            carry_on = (
                sum(w * self._continuation_prob(x, idx) for x, w in row.items())
                / row_total
                if row_total > 0
                else 0.0
            )
            length = 1 / (1 - min(carry_on, MAX_ERROR_RATE))
            self._chain_length_cache[key] = length
        return length

    def _expected_edits(self, char, idx):
        """Expected number of edits made to ``char`` at grid scale ``idx``."""
        key = (char, idx)
        expected = self._expected_edits_cache.get(key)
        if expected is None:
            probs = self._grid_probs(char, idx)
            row = self.substitution_table.get(char, self.substitution_table["default"])
            row_total = sum(row.values())
            # Expected insertions that follow a substitution
            after_substitution = (
                sum(
                    w * self._grid_probs(s, idx)["insert"] * self._chain_length(s, idx)
                    for s, w in row.items()
                )
                / row_total
                if row_total > 0
                else 0.0
            )
            expected = (
                probs["delete"]
                + probs["substitute"] * (1 + after_substitution)
                + probs["insert"] * self._chain_length(char, idx)
            )
            self._expected_edits_cache[key] = expected
        return expected

    def _word_expected_edits(self, word, idx):
        """
        Expected edits in ``word`` at grid scale ``idx``, given that at least one of
        its non-whitespace characters has an error (see ``corrupt_changing``).
        """
        core_edits, space_edits, p_unchanged = 0.0, 0.0, 1.0
        for char in word:
            if char in self.protected_chars:
                continue
            if char.isspace():
                space_edits += self._expected_edits(char, idx)
            else:
                core_edits += self._expected_edits(char, idx)
                p_unchanged *= self._grid_probs(char, idx)["correct"]
        p_changed = 1 - p_unchanged
        if p_changed <= 0:
            return 0.0
        return core_edits / p_changed + space_edits

    def can_change(self, word: str) -> bool:
        """Return whether `word` contains a non-whitespace character that can have an error."""
        for char in word:
            if char in self.protected_chars or char.isspace():
                continue
            probs = self.conditional_probs.get(char, self.conditional_probs["default"])
            if probs["substitute"] + probs["delete"] + probs["insert"] > 0:
                return True
        return False

    def plan_error_scale(
        self, word_counts: Mapping[str, float], target_edits: float
    ) -> tuple[float, float]:
        """
        Find the error scale that gives a target number of edits in the chosen words.

        Each word is assumed to be corrupted given that it has at least one error (see
        [corrupt_changing][scrambledtext.CharacterCorruptionEngine.corrupt_changing]).

        Args:
            word_counts: How many times each word was chosen.
            target_edits: The expected number of edits wanted.

        Returns:
            The scale and the expected number of edits at that scale. If the target is below the
                minimum (about one edit per word), the smallest scale; if it is above the
                maximum, the largest.
        """
        grid = self._scale_grid()

        def expected(idx):
            return sum(
                n * self._word_expected_edits(w, idx) for w, n in word_counts.items()
            )

        bottom, top = 1, len(grid) - 1  # Scale 0 cannot change any word
        min_edits = expected(bottom)
        if min_edits >= target_edits:
            return grid[bottom], min_edits
        max_edits = expected(top)
        if max_edits < target_edits:
            return grid[top], max_edits

        lo, hi = bottom, top  # expected(lo) < target_edits <= expected(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if expected(mid) < target_edits:
                lo = mid
            else:
                hi = mid
        e_lo, e_hi = expected(lo), expected(hi)
        frac = (target_edits - e_lo) / (e_hi - e_lo) if e_hi > e_lo else 0.0
        return grid[lo] + frac * (grid[hi] - grid[lo]), target_edits

    # --- Corruption ---------------------------------------------------------------

    def split_text(self, text: str) -> list[str]:
        """
        Split text into words, each with its trailing whitespace.

        Whitespace at the start of the text is kept with the first word, so joining the words
        gives back the text.

        Args:
            text: The text to split.

        Returns:
            The words.
        """
        return re.findall(r"\s*\S+\s*", text)

    @staticmethod
    def _word_errors(words, corrupted_words, chosen):
        """
        Word-level edit distance between the original and corrupted text, computed in
        time proportional to the text length.

        Words only interact when an edit to whitespace merges them, so the text is
        split into groups at every point where both the original and the corrupted
        word end in whitespace, and each group is compared on its own. This counts
        the errors that were made. On heavily corrupted text it can be very slightly
        above ``word_error_rate``, whose whole-text alignment can find coincidental
        matches between distant words.
        """
        errors, start, last = 0, None, len(words) - 1
        for i, (word, corrupted) in enumerate(zip(words, corrupted_words)):
            if start is None:
                if i not in chosen:
                    continue
                start = i
            clean_end = word[-1:].isspace() and corrupted[-1:].isspace()
            if clean_end or i == last:
                errors += levenshtein(
                    "".join(words[start : i + 1]).split(),
                    "".join(corrupted_words[start : i + 1]).split(),
                )
                start = None
        return errors

    def corrupt_text(self, text: str) -> tuple[str, float, float, float]:
        """
        Corrupt `text` to approximately the target WER and CER.

        Args:
            text: The text to corrupt.

        Returns:
            corrupted_text (str): The corrupted text.
            actual_wer (float): Word-level edit distance between the input and output, divided by
                the number of words.
            actual_cer (float): Character edit distance between the input and output, divided by
                the length of the text.
            effective_cer (float): The character edit distance divided by the length of the
                chosen words.

        Warns:
            RuntimeWarning: If a target cannot be reached: `target_cer` below the minimum for
                `target_wer`, above what the chosen words can hold, or too few words that can
                change.
        """
        words = self.split_text(text)
        num_words = len(words)
        if num_words == 0 or self.target_wer <= 0 or self.target_cer <= 0:
            # Nothing to corrupt (empty or whitespace-only text, or a zero target)
            return text, 0, 0, 0

        # Choose the words to change. Rounding at random makes the expected number of
        # chosen words exactly target_wer * num_words, even for short texts.
        changeable = [i for i, word in enumerate(words) if self.can_change(word)]
        wanted = self.target_wer * num_words
        num_to_change = int(wanted) + (self.rng.random() < wanted - int(wanted))
        if num_to_change > len(changeable):
            if int(wanted) > len(changeable):
                warnings.warn(
                    f"target_wer={self.target_wer} cannot be reached: only "
                    f"{len(changeable)} of {num_words} words contain characters that "
                    "can be corrupted.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            num_to_change = len(changeable)
        if num_to_change == 0:
            return text, 0, 0, 0
        chosen = set(self.rng.sample(changeable, num_to_change))

        # Find the error scale that gives the target CER over the whole text
        total_chars_count = len(text)
        target_edits = self.target_cer * total_chars_count
        word_counts = collections.Counter(words[i] for i in chosen)
        scale, expected_edits = self.plan_error_scale(word_counts, target_edits)

        # Warn only when the targets conflict on average. Rounding the number of words
        # up or down on one call moves this call's limits, but that is noise: judge the
        # limit at the expected number of words instead.
        per_expected_word = min(wanted, len(changeable)) / num_to_change
        if expected_edits > target_edits * (1 + 1e-9):
            if expected_edits * per_expected_word > target_edits * (1 + 1e-9):
                warnings.warn(
                    f"target_cer={self.target_cer} is below the minimum for "
                    f"target_wer={self.target_wer}: changing {wanted:.3g} words needs at "
                    f"least one edit each, an expected CER of about "
                    f"{expected_edits * per_expected_word / total_chars_count:.3f}. "
                    "The WER is kept. Lower target_wer or raise target_cer.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        elif expected_edits < target_edits * (1 - 1e-9):
            if expected_edits * per_expected_word < target_edits * (1 - 1e-9):
                warnings.warn(
                    f"target_cer={self.target_cer} cannot be reached by changing "
                    f"{wanted:.3g} of {num_words} words; the expected CER at the maximum "
                    f"error rate is {expected_edits * per_expected_word / total_chars_count:.3f}. "
                    "Increase target_wer or lower target_cer.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        scrambler = CharacterCorruptionEngine(
            self.conditional_probs,
            self.substitution_table,
            self.insertion_table,
            seed=self.rng,
            error_scale=scale,
            protected_chars=self.protected_chars,
        )

        # Corrupt the chosen words and measure the edit distance
        corrupted_words = []
        total_char_errors = 0
        chars_in_chosen_words = 0

        for i, word in enumerate(words):
            if i in chosen:
                corrupted_word = scrambler.corrupt_changing(word)
                total_char_errors += levenshtein(word, corrupted_word)
                chars_in_chosen_words += len(word)
            else:
                corrupted_word = word  # Leave the word uncorrupted
            corrupted_words.append(corrupted_word)

        corrupted_text = "".join(corrupted_words)

        actual_wer = self._word_errors(words, corrupted_words, chosen) / len(text.split())
        actual_cer = total_char_errors / total_chars_count
        effective_cer_value = (
            total_char_errors / chars_in_chosen_words if chars_in_chosen_words else 0
        )

        return corrupted_text, actual_wer, actual_cer, effective_cer_value
