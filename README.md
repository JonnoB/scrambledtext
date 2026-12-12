# scrambledtext

A Python library for creating synthetic corrupted OCR text using a Markov process.

# Overview

The `scrambledtext` library provides tools to simulate OCR (Optical Character Recognition) errors in text by applying various types of corruptions such as character substitutions, deletions, and insertions. It uses probability distributions derived from aligned text pairs to generate realistic OCR-like errors. It is simple, containing only a handful of functions and classes, and depends only on the Python standard library (Python 3.9+).

The library was developed for the paper "[Scrambled text: training Language Models to correct OCR errors using synthetic data](https://arxiv.org/abs/2409.19735)" The code for this paper can be found at [scrambledtext_analysis](https://github.com/JonnoB/scrambledtext_analysis) and [training_lms_with_synthetic_data](https://github.com/JonnoB/training_lms_with_synthetic_data)

The library uses character-aligned parallel texts to create the conditional 1-gram transmission distributions for a Markov process. The created character transfer probabilities are 

- **Correct**: The character passes through the network unchanged
- **Substitute**: The character is substituted using the probability distribution specific to that character
- **Insert**: The character is kept and a run of new characters is inserted after it. Each inserted character is drawn from a distribution specific to the character before it, and after each one a continuation probability decides whether the run carries on
- **Delete**: The character is deleted

For each character the four probabilities sum to 1. Characters that are not in the tables use default values, which are weighted by how often each character occurs in the training text, so an unseen character behaves like an average character. Line breaks, carriage returns and tabs are never corrupted by default (see `protected_chars` below).

A diagram of the Markov process/network is shown below

![corruption_network](https://github.com/user-attachments/assets/257d6e57-08dd-447d-8fd9-c86b7a2cde8f)


The transmission probabilities are learnt from line-aligned text. A valuable library for creating line-aligned text is [genelog](https://github.com/microsoft/genalog). Although `scrambledtext` was developed for English, the library is language and script agnostic, as the functions are a general Markov process that acts as a simple simulator for the kind of errors observed in OCR.

# Features

- Calculate probability distributions for text alignment errors
- Generate synthetic corrupted text based on learned error patterns
- Adjust corruption levels to target specific Word Error Rates (WER) and Character Error Rates (CER)
- Save and load probability distributions to/from JSON files

# Installation
The library is not available on PyPi but can be installed directly from github using

`python -m pip install git+https://github.com/JonnoB/scrambledtext`

# Usage

There are two main ways to use the library, generating the corruption tables or corrupting text. See below for examples

## Using the bundled distributions

The library ships with corruption distributions learnt from English archival newspapers (the BLN600 and Overproof collections), so you can corrupt text straight away:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

engine = CorruptionEngine.from_distributions(
    load_example_distribs(), target_wer=0.2, target_cer=0.05, seed=42
)
corrupted_text, actual_wer, actual_cer, effective_cer = engine.corrupt_text(
    "This is a sample text to be corrupted."
)
```

`load_example_distribs()` returns a dict with the keys `character_distribution`, `conditional`, `substitutions` and `insertions`. `ProbabilityDistributions.load_example()` returns the same data as a `ProbabilityDistributions` object.

The bundled tables were made with an earlier version of the library, so they have no continuation table; the engine then uses each inserted character's insertion probability to decide whether a run continues. Rare characters that the archival OCR often misread, such as curly quotes, accented letters and dashes, have high error rates in these tables, so modern text that uses them will see those characters corrupted more than plain letters.

## Calculating Corruption Probabilities

The aligned pairs must be character aligned: each ground truth string and its noisy version have the same length, with a gap character (`@` by default) marking where a character was deleted from the noisy text or inserted into it. If `@` appears in your real text, choose a different gap character with `ProbabilityDistributions(aligned_texts, gap_char="_")`.

```python
from scrambledtext import ProbabilityDistributions

# Prepare aligned text pairs (ground truth and noisy text)
aligned_texts = [
    ("This is a sample.", "Th1s iz a sampl3."),  # substitutions only
    ("Another example.", "An0ther examp1e@"),    # the final '.' was deleted
    ("Hello@ world", "Hello, world"),            # a ',' was inserted
    # ... more aligned text pairs ...
]

# Calculate probability distributions
probs = ProbabilityDistributions(aligned_texts)

# Save the calculated probabilities to a JSON file
probs.save_to_json('probabilities.json')

```

## Corrupting Text

```python
from scrambledtext import ProbabilityDistributions, CorruptionEngine

# Load pre-calculated probability distributions
probs = ProbabilityDistributions.load_from_json('probabilities.json')

# Create a corruption engine (seed is optional and makes the output reproducible)
engine = CorruptionEngine.from_distributions(
    probs,
    target_wer=0.2,
    target_cer=0.1,
    seed=42,
)

# Corrupt some text
original_text = "This is a sample text to be corrupted."
corrupted_text, actual_wer, actual_cer, effective_cer = engine.corrupt_text(original_text)

print(f"Original: {original_text}")
print(f"Corrupted: {corrupted_text}")
print(f"Actual WER: {actual_wer:.2f}")
print(f"Actual CER: {actual_cer:.2f}")
print(f"Effective CER: {effective_cer:.2f}")

```

## Protected characters

Characters in `protected_chars` are passed through unchanged, with nothing inserted after them. The default is `DEFAULT_PROTECTED_CHARS`, the line break, carriage return and tab, because the tables are learnt from line-aligned text and have no statistics for them. To protect other characters, or none:

```python
engine = CorruptionEngine.from_distributions(probs, protected_chars="\n\r\t|")
engine = CorruptionEngine.from_distributions(probs, protected_chars=())
```

## How WER and CER targeting works

The defaults are `target_wer=0.2` and `target_cer=0.05`.

1. `target_wer` sets the fraction of words chosen for corruption. Each word includes its trailing whitespace, so spaces can be corrupted and words merged.
2. The engine finds one factor to multiply every character's learned error probability by, so that the expected number of edits in the chosen words gives `target_cer` over the whole text. The expected edits include insertion chains, so the target is hit on average. Because every character is scaled by the same factor, characters keep their learned error rates relative to each other: a character that is often misread stays more error prone than one that rarely is. A character's error probability is capped at `MAX_ERROR_RATE` (0.99).
3. The chosen words are corrupted with the Markov process, and the result is measured with the Levenshtein (edit) distance.

At high error rates the measured CER can fall a little short of the target (about 0.18–0.19 for a target of 0.2), because neighbouring edits can overlap: a deletion next to an insertion is a single substitution in the edit distance.

`actual_cer` is the edit distance divided by the length of the whole text, and `effective_cer` the edit distance divided by the length of the chosen words. If `target_cer` cannot be reached with the chosen words (for example a high CER with a low WER), a `RuntimeWarning` is raised and the maximum error rate is used.

The Levenshtein functions are available as `levenshtein(a, b)` and `character_error_rate(reference, hypothesis)`, so you can measure CER without another dependency.

## Saved tables

`save_to_json` writes format version 2, which adds the `continuation` table. Files from earlier versions still load; they have no continuation table and are handled as described above for the bundled tables.

# Running the tests

```
python -m unittest discover -s tests
```


# License

This project is licensed under the MIT License - see the LICENSE file for details.

# Citing this repo

If this repo is helpful in your work, please cite the article published in the International Journal on Document Analysis and Recognition (IJDAR).

Scrambled text: training Language Models to correct OCR errors using synthetic data: https://doi.org/10.1007/s10032-025-00522-0

# To Do
- Create aligned demo text
