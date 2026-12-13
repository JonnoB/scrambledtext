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

Aligning text by hand is impractical for real data.
[`align_texts`][scrambledtext.align_texts] does it for you, with a minimum edit distance
alignment. It is fast enough for whole pages as well as single lines:

```python
from scrambledtext import ProbabilityDistributions, align_texts

pairs = [
    ("The quick brown fox", "Tbe qnick brown fox,"),
    ("jumps over the lazy dog", "jumps ovcr the lazydog"),
]
aligned = [align_texts(gt, ocr) for gt, ocr in pairs]
print(aligned[0])  # ('The quick brown fox@', 'Tbe qnick brown fox,')
probs = ProbabilityDistributions(aligned)
```

The gap character must not occur in the real text, and `align_texts` raises an error if
it does. If `@` appears in your text, choose another gap character and pass the same one
to both:

```python
from scrambledtext import ProbabilityDistributions, align_texts

aligned = align_texts("email me@home", "emai1 me@h0me", gap_char="_")
probs = ProbabilityDistributions([aligned], gap_char="_")
```

When two alignments are equally good, `align_texts` picks one by a fixed rule. For
example, `rn` read as `m` is recorded either as `r` substituted and `n` deleted or the
other way round, the same way every time. Over a large corpus this has little effect on
the tables.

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
character before it, so `P(I|x)` is the probability that a run starts after `x`. The
characters in the run go into the `insertions` table, each against the character before
it. So in `("a@@@b", "axyzb")`, `a` has one insertion run, `x` is inserted after `a`, `y`
after `x` and `z` after `y`.

An insertion after a substituted or deleted character, or at the start of a line, adds to
the `insertions` table but not to any character's insertion probability, because the
corruption process handles those cases differently: after a substitution, the
replacement character's own `P(I|x)` decides whether a run follows (see
[the corruption network](how-it-works.md)).

## File format

[`save_to_json`][scrambledtext.ProbabilityDistributions.save_to_json] writes format
version 2, in which `P(I|x)` counts insertion runs. Files from earlier versions still load. Their `P(I|x)` counts inserted characters, so it
can be above 1; the engine normalises each row before use.

## Rebuilding the bundled tables

[`scripts/build_tables.py`](https://github.com/JonnoB/scrambledtext/blob/main/scripts/build_tables.py)
builds the bundled tables from OverProof evaluation datasets 2 and 3, which you download
separately. It shows how to prepare real data: the OverProof files are line aligned and
are aligned line by line, while whole articles are aligned at once for BLN600.

```bash
python scripts/build_tables.py --out my_tables.json
python scripts/build_tables.py --bln600 --out my_tables.json  # also learn from BLN600
```

[BLN600](https://aclanthology.org/2024.lrec-main.219) is licensed CC BY-NC-ND 4.0, so tables
learnt from it are for your own, non-commercial use, and are not bundled. OverProof
dataset 1, whose ground truth was corrected by Trove volunteers and still contains OCR
errors, is not used.
