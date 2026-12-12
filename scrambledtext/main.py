
"""
scrambledtext

This library provides tools for simulating text corruption, particularly useful for testing OCR systems or generating synthetic data for machine learning tasks.

Key Components:
1. ProbabilityDistributions: A class for calculating and managing probability distributions of text alignment errors.
2. CorruptionEngine: A class for corrupting entire texts based on target Word Error Rate (WER) and Character Error Rate (CER).

The library includes functions for loading example distributions, scaling error probabilities, and measuring edit distance and CER.

Usage:
1. Load or create probability distributions using ProbabilityDistributions class.
2. Initialize a CorruptionEngine with the distributions and desired error rates.
3. Use the CorruptionEngine to corrupt text samples.

Example:
    distribs = load_example_distribs()
    engine = CorruptionEngine(
        distribs['conditional'],
        distribs['substitutions'],
        distribs['insertions'],
        target_wer=0.2,
        target_cer=0.05,
        seed=42,
    )
    corrupted_text, actual_wer, actual_cer, effective_cer = engine.corrupt_text("Your sample text here")

For detailed usage of individual components, refer to their respective class and method docstrings.
"""
import collections
import re
import random
import math
import json
import warnings
from importlib import resources

_NO_ERRORS = {"correct": 1.0, "substitute": 0.0, "delete": 0.0, "insert": 0.0}

__all__ = [
    "load_example_distribs",
    "ProbabilityDistributions",
    "CharacterCorruptionEngine",
    "CorruptionEngine",
    "levenshtein",
    "character_error_rate",
    "word_error_rate",
    "scale_error_probs",
    "MAX_ERROR_RATE",
    "DEFAULT_PROTECTED_CHARS",
    "frequency_weighted_defaults",
]

EXAMPLE_DISTRIBS_FILE = "corruption_distribs.json"
FORMAT_VERSION = 2

DEFAULT_PROTECTED_CHARS = frozenset("\n\r\t")
"""Characters that are never corrupted by default. The bundled tables come from
line-aligned text, so they have no statistics for line breaks or tabs."""


def _normalise(weights):
    total = sum(weights.values())
    return {k: v / total for k, v in sorted(weights.items())} if total > 0 else {}


def frequency_weighted_defaults(character_distribution, conditional, substitutions, insertions):
    """
    Compute 'default' table entries from the per-character tables, weighting each
    character by how often it occurs.

    Returns (conditional, substitution, insertion) defaults:
    - conditional: the frequency-weighted average of the (normalised) rows, so an
      unseen character has the error rate of an average character.
    - substitution: the distribution of all substituted-in characters.
    - insertion: the distribution of characters inserted after ground truth characters.
    Existing 'default' entries are ignored.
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


def load_example_distribs():
    """
    Load the default corruption distributions. These distributions are based on english text from archival newspapers. Specifically the BLN600 and Overproof collections.
    See library readme for details.

    Returns a dict with the keys 'character_distribution', 'conditional',
    'substitutions' and 'insertions'.
    """
    json_text = (
        resources.files("scrambledtext")
        .joinpath(EXAMPLE_DISTRIBS_FILE)
        .read_text(encoding="utf-8")
    )
    return json.loads(json_text)


class ProbabilityDistributions:
    """
    A class to calculate and manage probability distributions for text alignment errors,
    such as deletions, insertions, and substitutions, between ground truth text and noisy text.

    This class processes aligned text pairs, calculates various probability distributions,
    and provides methods to save and load these distributions to and from JSON files.

    Attributes
    ----------
    deletion_counts : defaultdict
        Counts of deletions observed for each character in the ground truth text.
    insertion_counts : defaultdict of defaultdicts
        Counts of insertions observed after each character in the ground truth text.
    substitution_counts : defaultdict of defaultdicts
        Counts of substitutions observed for each character in the ground truth text.
    character_counts : defaultdict
        Counts of occurrences of each character in the ground truth text.
    character_distribution : dict
        Probability distribution of characters based on their occurrence in the ground truth text.
    conditional : dict
        Conditional probabilities of correct matches, substitutions, deletions, and insertions for each character.
    substitutions : dict
        Conditional probability distribution of substitutions for each character.
    insertions : dict
        Distribution of inserted characters, given the previous character in the noisy text.
    continuation : dict
        For each inserted character, the probability that another insertion follows it.

    Methods
    -------
    __init__(self, aligned_texts, gap_char="@")
        Processes the aligned text pairs and builds the probability tables.
    initialize_counters(self)
        Initializes the counters for deletions, insertions, substitutions, and character occurrences.
    update_counts(self, gt, noise)
        Updates the counts for deletions, insertions, and substitutions based on aligned text pairs.
    calculate_character_distribution(self)
        Calculates the distribution of characters based on their counts in the ground truth text.
    calculate_conditional_probs(self)
        Calculates the conditional probabilities for each character.
    generate_substitution_insertion_tables(self)
        Generates the substitution and insertion tables based on observed counts.
    add_default_values(self)
        Adds default probability values for characters not explicitly listed in the tables.
    save_to_json(self, file_path)
        Saves the current state of character distribution, conditional probabilities, substitutions,
        and insertions to a JSON file.
    load_from_json(cls, file_path)
        Loads character distribution, conditional probabilities, substitutions, and insertions
        from a JSON file and returns an instance of ProbabilityDistributions.
    load_example(cls)
        Returns an instance holding the bundled example distributions.
    calculate_joint_probabilities(self)
        Calculates the joint probabilities by multiplying conditional probabilities by the character distribution
        and summing these joint probabilities.
    """

    def __init__(self, aligned_texts, gap_char="@"):
        """
        Parameters
        ----------
        aligned_texts : iterable of (str, str)
            Character-aligned (ground truth, noisy) pairs. Each pair must have the
            same length, with ``gap_char`` marking positions where a character is
            missing (a deletion in the noisy text, or an insertion in the ground truth).
        gap_char : str, default "@"
            The character used to mark alignment gaps. Choose a character that does
            not occur in the real text.

        To load saved tables instead, use ``load_from_json`` or ``load_example``.
        """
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

    def initialize_counters(self):
        """Create empty counters for all the statistics learned from aligned text."""
        nested = lambda: collections.defaultdict(lambda: collections.defaultdict(int))
        self.character_counts = collections.defaultdict(int)
        self.deletion_counts = collections.defaultdict(int)
        self.substitution_counts = nested()
        # Insertion runs that start after a correctly read ground truth character
        self.insertion_run_counts = collections.defaultdict(int)
        # Inserted characters, keyed by the previous character in the noisy text
        self.insertion_counts = nested()
        # How often each inserted character occurs, and how often another insertion follows it
        self.inserted_counts = collections.defaultdict(int)
        self.continued_counts = collections.defaultdict(int)

    def update_counts(self, gt, noise):
        """
        Update the counts from one aligned (ground truth, noisy) pair.

        Each ground truth character has exactly one outcome: correct, substituted or
        deleted. A correct character can also be followed by a run of inserted
        characters, which counts once, as an insertion, towards that character. So
        every character's correct, substitute, delete and insert probabilities sum
        to 1, matching the corruption process.

        Inserted characters are recorded against the previous character in the noisy
        text, which is how the engine looks them up, and each inserted character
        records whether the run continues after it.

        Runs that follow a substitution, a deletion or the start of the line add to
        the insertion and continuation tables, but not to any character's
        insertion probability.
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

        for pos, (gt_char, noise_char) in enumerate(pairs):
            if gt_char == gap:  # Insertion
                if not in_run and last_outcome == "correct":
                    self.insertion_run_counts[last_gt_char] += 1
                in_run = True
                if last_output is not None:
                    self.insertion_counts[last_output][noise_char] += 1
                self.inserted_counts[noise_char] += 1
                if pos + 1 < len(pairs) and pairs[pos + 1][0] == gap:
                    self.continued_counts[noise_char] += 1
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

    def calculate_character_distribution(self):
        """
        Calculate the distribution of characters based on their counts.
        """
        total_characters = sum(self.character_counts.values())
        if total_characters == 0:
            raise ValueError("The aligned texts contain no ground truth characters.")
        character_distribution = {
            char: count / total_characters
            for char, count in sorted(self.character_counts.items())
        }
        return character_distribution

    def calculate_conditional_probs(self):
        """
        Calculate the conditional probabilities for each character.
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

    def generate_substitution_insertion_tables(self):
        """
        Generate the substitution and insertion tables based on observed counts.

        Also sets ``self.continuation``: for each inserted character, the probability
        that another insertion follows it.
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

        total_inserted = sum(self.inserted_counts.values())
        self.continuation = {
            char: self.continued_counts.get(char, 0) / count
            for char, count in sorted(self.inserted_counts.items())
        }
        self.continuation["default"] = (
            sum(self.continued_counts.values()) / total_inserted if total_inserted else 0.0
        )

        return substitutions, insertions

    def add_default_values(self):
        """
        Add 'default' entries, used for characters that are not in the tables.

        The defaults are weighted by how often each character occurs, so an unseen
        character behaves like an average character of the training text (see
        ``frequency_weighted_defaults``). When the insertion counts are available,
        the default insertion distribution is the pooled distribution of every
        inserted character.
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

    def calculate_joint_probabilities(self):
        """
        Calculate the joint probabilities by multiplying conditional probabilities by the character distribution
        and then sum these joint probabilities.
        """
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

    def save_to_json(self, file_path):
        """
        Save the character distribution, conditional probabilities, substitutions, and insertions to a JSON file.

        :param file_path: The path to the JSON file where the data will be saved.
        """
        data = {
            "character_distribution": self.character_distribution,
            "conditional": self.conditional,
            "substitutions": self.substitutions,
            "insertions": self.insertions,
            "continuation": getattr(self, "continuation", None),
            "gap_char": getattr(self, "gap_char", "@"),
            "format_version": FORMAT_VERSION,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load_from_json(cls, file_path):
        """
        Load the character distribution, conditional probabilities, substitutions, and insertions from a JSON file
        and return a new instance of ProbabilityDistributions.

        :param file_path: The path to the JSON file where the data is stored.
        :return: An instance of ProbabilityDistributions with the loaded data.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls._from_dict(data)

    @classmethod
    def load_example(cls):
        """
        Return a ProbabilityDistributions instance holding the bundled example
        distributions (see ``load_example_distribs``).
        """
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
        # Files saved before version 2 have no continuation table; the engine then
        # uses each inserted character's insertion probability instead.
        instance.continuation = data.get("continuation")

        # Add default values if they are not present in the loaded data
        if "default" not in instance.conditional:
            instance.add_default_values()

        return instance


MAX_ERROR_RATE = 0.99
"""Upper limit on any character's total error probability once scaled. Keeping it
below 1 guarantees that insertion chains end."""

_ACTIONS = ("Correct", "Substituted", "Deleted", "Inserted")


def levenshtein(a, b):
    """
    Return the Levenshtein (edit) distance between ``a`` and ``b``.

    Works on any sequences, so it gives character distance for strings and word
    distance for lists of words.
    """
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (char_a != char_b),  # substitution
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(reference, hypothesis):
    """Return the CER: the edit distance divided by the length of ``reference``."""
    return levenshtein(reference, hypothesis) / len(reference) if reference else 0.0


def word_error_rate(reference, hypothesis):
    """
    Return the WER: the word-level edit distance divided by the number of words in
    ``reference``. Words are split on whitespace.
    """
    ref_words, hyp_words = reference.split(), hypothesis.split()
    return levenshtein(ref_words, hyp_words) / len(ref_words) if ref_words else 0.0


def scale_error_probs(probs, scale, max_error_rate=MAX_ERROR_RATE):
    """
    Scale one character's error probabilities by a common factor.

    The row is first normalised so its four values sum to 1. The total error
    probability (substitute + delete + insert) is then multiplied by ``scale`` and
    capped at ``max_error_rate``. The split between the three error types is kept,
    so characters keep their learned error rates relative to each other.

    Parameters:
    - probs: dict with the keys 'correct', 'substitute', 'delete' and 'insert'.
    - scale: non-negative factor applied to the total error probability.
    - max_error_rate: upper limit on the total error probability.

    Returns:
    - A new dict with the same keys, summing to 1.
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
    def __init__(self, char):
        self.original = char
        self.current = char
        self.state = "Correct"
        self.insertions = []


class CharacterCorruptionEngine:
    """
    Corrupts characters one at a time using the Markov process described in the README.

    Parameters
    ----------
    conditional_probs, substitution_table, insertion_table : dict
        The tables from ``ProbabilityDistributions``; each must include a 'default' entry.
    seed : int or random.Random, optional
        Seed or random number generator, for reproducible corruption. If omitted, a
        new unseeded generator is used.
    error_scale : float, optional
        If given, every character's error probability is multiplied by this factor
        (see ``scale_error_probs``). If omitted, the learned probabilities are used
        as they are.
    continuation_table : dict, optional
        For each inserted character, the probability that another insertion follows
        (``ProbabilityDistributions.continuation``). If omitted, as for tables saved
        before version 2, the inserted character's own insertion probability is used.
    protected_chars : iterable of str, default DEFAULT_PROTECTED_CHARS
        Characters that are passed through unchanged, with nothing inserted after them.
    """

    def __init__(
        self,
        conditional_probs,
        substitution_table,
        insertion_table,
        seed=None,
        error_scale=None,
        continuation_table=None,
        protected_chars=DEFAULT_PROTECTED_CHARS,
    ):
        self.conditional_probs = conditional_probs
        self.substitution_table = substitution_table
        self.insertion_table = insertion_table
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)
        self.error_scale = error_scale
        self.continuation_table = continuation_table
        self.protected_chars = frozenset(protected_chars)
        self._scaled_probs_cache = {}
        _check_tables(conditional_probs, substitution_table, insertion_table)

    def process_character(self, char):
        """Run one ``Character`` through the Markov process and return its output characters."""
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

    def continuation_prob(self, inserted_char):
        """Probability that another insertion follows ``inserted_char``."""
        if self.continuation_table is None:
            return self.action_probs(inserted_char)["insert"]
        p = self.continuation_table.get(inserted_char, self.continuation_table["default"])
        return min(p, MAX_ERROR_RATE)

    def continues_insertion(self, inserted_char):
        if self.continuation_table is None:
            return self.choose_action(inserted_char) == "Inserted"
        return self.rng.random() < self.continuation_prob(inserted_char)

    def action_probs(self, char):
        """Return the (possibly scaled) correct/substitute/delete/insert probabilities for ``char``."""
        key = char if char in self.conditional_probs else "default"
        if self.error_scale is None:
            return self.conditional_probs[key]
        probs = self._scaled_probs_cache.get(key)
        if probs is None:
            probs = scale_error_probs(self.conditional_probs[key], self.error_scale)
            self._scaled_probs_cache[key] = probs
        return probs

    def choose_action(self, char):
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

    def substitute(self, char):
        sub_options = self.substitution_table.get(
            char, self.substitution_table["default"]
        )
        choices = list(sub_options.keys())
        weights = list(sub_options.values())
        return self.rng.choices(choices, weights=weights)[0]

    def insert_character(self, prev_char):
        insert_options = self.insertion_table.get(
            prev_char, self.insertion_table["default"]
        )
        choices = list(insert_options.keys())
        weights = list(insert_options.values())
        return self.rng.choices(choices, weights=weights)[0]

    def finalize(self, char):
        return [char.current] + char.insertions

    def _corrupt(self, text):
        corrupted_chars = []
        for char in text:
            if char in self.protected_chars:
                corrupted_chars.append(char)
            else:
                corrupted_chars.extend(self.process_character(Character(char)))
        return "".join(corrupted_chars)

    def corrupt_changing(self, text):
        """
        Corrupt ``text`` given that at least one of its non-whitespace characters
        has an error, so the word itself changes.

        This samples exactly from the corruption process under that condition,
        without retrying: the first error among the non-whitespace characters is
        drawn with the right probability, the non-whitespace characters before it are
        kept, and everything else is corrupted as usual (whitespace at its learned
        rate). If no non-whitespace character can have an error, ``text`` is returned.
        """
        positions, weights = [], []
        survive = 1.0  # Probability that every earlier character was kept
        for i, char in enumerate(text):
            if char in self.protected_chars or char.isspace():
                continue
            error = 1 - self.action_probs(char)["correct"]
            if error > 0:
                positions.append(i)
                weights.append(survive * error)
                survive *= 1 - error
        if not positions:
            return text

        first = self.rng.choices(positions, weights=weights)[0]
        probs = self.action_probs(text[first])
        char = Character(text[first])
        char.state = self.rng.choices(
            _ACTIONS[1:],
            weights=[probs["substitute"], probs["delete"], probs["insert"]],
        )[0]
        # Whitespace before the first error is corrupted as usual; other characters are kept
        prefix = "".join(
            self._corrupt(c) if c.isspace() else c for c in text[:first]
        )
        return (
            prefix
            + "".join(self.process_character(char))
            + self._corrupt(text[first + 1 :])
        )

    def corrupt_characters(self, text):
        """
        Corrupt every character of ``text``.

        Returns the corrupted text and its CER: the Levenshtein distance from
        ``text`` divided by the length of ``text``.
        """
        corrupted_text = self._corrupt(text)
        return corrupted_text, character_error_rate(text, corrupted_text)


class CorruptionEngine:
    """
    Corrupts text based on a target WER and CER, and returns the corrupted text along with the actual WER, CER, and effective CER.

    ``target_wer`` sets the fraction of words that are changed: that many words are
    chosen and each is corrupted given that it has at least one error in its
    non-whitespace characters. Whitespace is corrupted at its learned rate, so it can
    merge or split words; the measured WER is therefore somewhat above
    ``target_wer`` at higher CERs (about 0.22 for a target of 0.2 at a CER of 0.05). The engine then
    finds a single factor to scale every character's learned error probability by, so
    that the expected number of edits in the chosen words gives ``target_cer`` over
    the whole text. Characters keep their learned error rates relative to each other.
    The returned WER and CER are measured with the Levenshtein distance.

    Every changed word needs at least one edit, so a WER sets a minimum CER of about
    ``target_wer`` divided by the average word length (including the following
    space): about 0.04 for a WER of 0.2 in English. If ``target_cer`` is lower, a
    warning is raised and the WER is kept, with about one edit per changed word.

    The engine caches values computed from the tables the first time it uses them,
    so do not change the tables after creating it; create a new engine instead.
    ``target_wer`` and ``target_cer`` can be changed at any time.

    Parameters
    ----------
    conditional_probs, substitution_table, insertion_table : dict
        The tables from ``ProbabilityDistributions``; each must include a 'default' entry.
    target_wer : float, default 0.2
        Target WER: the fraction of words to change.
    target_cer : float, default 0.05
        Target CER over the whole text.
    seed : int or random.Random, optional
        Seed or random number generator, for reproducible corruption.
    continuation_table : dict, optional
        See ``CharacterCorruptionEngine``.
    protected_chars : iterable of str, default DEFAULT_PROTECTED_CHARS
        Characters that are never corrupted, by default line breaks and tabs.
    """

    _GRID_SIZE = 400
    _GRID_MIN = 1e-4

    def __init__(
        self,
        conditional_probs,
        substitution_table,
        insertion_table,
        target_wer=0.2,
        target_cer=0.05,
        seed=None,
        continuation_table=None,
        protected_chars=DEFAULT_PROTECTED_CHARS,
    ):
        _check_tables(conditional_probs, substitution_table, insertion_table)
        if continuation_table is not None and "default" not in continuation_table:
            raise ValueError("continuation_table must include a 'default' entry")
        self.continuation_table = continuation_table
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
    def from_distributions(cls, distributions, **kwargs):
        """
        Create an engine from a ``ProbabilityDistributions`` instance, or from a dict
        such as the one returned by ``load_example_distribs``. Extra keyword arguments
        (target_wer, target_cer, seed) are passed to the constructor.
        """
        if isinstance(distributions, dict):
            tables = (
                distributions["conditional"],
                distributions["substitutions"],
                distributions["insertions"],
            )
            continuation = distributions.get("continuation")
        else:
            tables = (
                distributions.conditional,
                distributions.substitutions,
                distributions.insertions,
            )
            continuation = getattr(distributions, "continuation", None)
        kwargs.setdefault("continuation_table", continuation)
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
        if self.continuation_table is None:
            return self._grid_probs(char, idx)["insert"]
        p = self.continuation_table.get(char, self.continuation_table["default"])
        return min(p, MAX_ERROR_RATE)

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

    def can_change(self, word):
        """Return True if ``word`` contains a non-whitespace character that can have an error."""
        for char in word:
            if char in self.protected_chars or char.isspace():
                continue
            probs = self.conditional_probs.get(char, self.conditional_probs["default"])
            if probs["substitute"] + probs["delete"] + probs["insert"] > 0:
                return True
        return False

    def plan_error_scale(self, word_counts, target_edits):
        """
        Find the error scale at which the expected number of edits in the given words,
        each corrupted given that it has at least one error, equals ``target_edits``.

        ``word_counts`` maps each word to how many times it was chosen. Returns the
        scale and the expected number of edits at that scale. If the target is below
        the minimum (about one edit per word), returns the smallest scale; if it is
        above the maximum, returns the largest.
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

    def split_text(self, text):
        """
        Split the text into words, keeping punctuation and spaces as part of the words.
        This function ensures that spaces and punctuation are preserved in the corruption process.
        Any whitespace at the start of the text is kept with the first word.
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

    def corrupt_text(self, text):
        """
        Corrupt ``text`` to approximately the target WER and CER.

        Returns
        -------
        corrupted_text : str
        actual_wer : float
            Word-level Levenshtein distance between the input and output, divided by
            the number of words (see ``word_error_rate``).
        actual_cer : float
            Levenshtein distance between the input and output, divided by the length of the text.
        effective_cer : float
            The same distance divided by the length of the chosen words.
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
        if expected_edits > target_edits * (1 + 1e-9):
            warnings.warn(
                f"target_cer={self.target_cer} is below the minimum for "
                f"target_wer={self.target_wer}: changing {num_to_change} words needs at "
                f"least one edit each, an expected CER of about "
                f"{expected_edits / total_chars_count:.3f}. The WER is kept. "
                "Lower target_wer or raise target_cer.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif expected_edits < target_edits * (1 - 1e-9):
            warnings.warn(
                f"target_cer={self.target_cer} cannot be reached by changing "
                f"{num_to_change} of {num_words} words; the expected "
                f"CER at the maximum error rate is {expected_edits / total_chars_count:.3f}. "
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
            continuation_table=self.continuation_table,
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
