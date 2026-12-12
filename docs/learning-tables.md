# Learning tables from aligned text

The bundled tables come from English archival newspapers. To mimic a different OCR
engine, script, language or kind of document, learn tables from your own OCR output.

## What you need: character-aligned text

[`ProbabilityDistributions`][scrambledtext.ProbabilityDistributions] learns from pairs of
ground truth text and the OCR output for the same text, **aligned character by character**:

- the two strings have the same length;
- where the OCR output is missing a character (a deletion), it has the gap character, `@`
  by default;
- where the OCR output has an extra character (an insertion), the ground truth has the gap
  character.

```python
aligned_texts = [
    ("This is a sample.", "Th1s iz a sampl3."),  # substitutions only
    ("Another example.", "An0ther examp1e@"),    # the final '.' was deleted
    ("Hello@ world", "Hello, world"),            # a ',' was inserted
]
```

Reading each column of a pair gives one of four cases:

| Ground truth | OCR output | Recorded as |
|---|---|---|
| `a` | `a` | `a` read correctly |
| `a` | `o` | `a` substituted by `o` |
| `a` | `@` | `a` deleted |
| `@` | `x` | `x` inserted |

Aligning text by hand is impractical for real data. The
[genalog](https://github.com/microsoft/genalog) library aligns ground truth and OCR text
for you.

If `@` appears in your real text, choose another gap character:

```python
from scrambledtext import ProbabilityDistributions

probs = ProbabilityDistributions(
    [("email me@home", "emai1 me@h0me"), ("ok_", "o__")], gap_char="_"
)
```

## Learn and save the tables

```python
from scrambledtext import ProbabilityDistributions

probs = ProbabilityDistributions(aligned_texts)
probs.save_to_json("probabilities.json")
```

Load them again, and corrupt text with them:

```python
from scrambledtext import CorruptionEngine, ProbabilityDistributions

probs = ProbabilityDistributions.load_from_json("probabilities.json")
engine = CorruptionEngine.from_distributions(
    probs, target_wer=0.5, target_cer=0.15, seed=42
)
print(engine.corrupt_text("This is a sample text to be corrupted."))
```

A few short pairs like these only show the format. Real tables need enough aligned text for
each character to appear many times; the bundled tables were learnt from two newspaper
collections.

## What the tables contain

| Attribute | Contents |
|---|---|
| `conditional` | For each character, the probabilities that it is read correctly (`correct`), substituted (`substitute`), deleted (`delete`), or kept with a run of insertions after it (`insert`). Each row sums to 1. |
| `substitutions` | For each character, the characters it is misread as, with their probabilities. |
| `insertions` | For each character of the OCR output, the characters inserted after it. |
| `continuation` | For each inserted character, the probability that another insertion follows it. |
| `character_distribution` | How often each ground truth character occurs. |

Each table also has a `default` entry, used for characters that never appeared in the
training text (see [Unseen characters](how-it-works.md#unseen-characters)).

```python
probs = ProbabilityDistributions(aligned_texts)
print(probs.conditional["s"])
print(probs.substitutions["s"])
print(probs.calculate_joint_probabilities())  # overall rates, weighted by frequency
```

## How insertions are counted

A run of inserted characters counts **once**, as an insertion by the correctly read
character before it. The characters in the run go into the `insertions` table, each
against the character before it, and the `continuation` table records how often a run
carries on after each inserted character. So in `("a@@@b", "axyzb")`, `a` has one
insertion run, `x` is inserted after `a`, `y` after `x` and `z` after `y`, and the run
continues after `x` and `y` but stops after `z`.

An insertion after a substituted or deleted character, or at the start of a line, adds to
the `insertions` and `continuation` tables but not to any character's insertion
probability, because the corruption process handles those cases differently.

## File format

[`save_to_json`][scrambledtext.ProbabilityDistributions.save_to_json] writes format
version 2, which includes the `continuation` table. Files from earlier versions, such as
the bundled tables, still load. They have no continuation table, so the engine decides
whether an insertion run carries on using each inserted character's own insertion
probability.
