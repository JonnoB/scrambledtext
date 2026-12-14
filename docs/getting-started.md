# Getting started

## Install

`scrambledtext` needs Python 3.10 or later. Its one dependency is
[rapidfuzz](https://github.com/rapidfuzz/RapidFuzz), for fast edit distances. It
installs from [PyPI](https://pypi.org/project/scrambledtext/):

```bash
python -m pip install scrambledtext
```

or, in a [uv](https://docs.astral.sh/uv/) project:

```bash
uv add scrambledtext
```

## Corrupt some text

The library ships with error tables learnt from English archival newspapers, so you can
corrupt text straight away:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

engine = CorruptionEngine.from_distributions(
    load_example_distribs(),
    target_wer=0.2,   # change 20% of the words
    target_cer=0.05,  # with 5% of characters in error overall
    seed=42,          # optional: makes the output reproducible
)

text = "It was the best of times, it was the worst of times."
corrupted_text, wer, cer, effective_cer = engine.corrupt_text(text)

print(corrupted_text)
print(f"WER {wer:.2f}, CER {cer:.2f}")
```

[`corrupt_text`][scrambledtext.CorruptionEngine.corrupt_text] returns four values:

| Value | Meaning |
|---|---|
| `corrupted_text` | The corrupted text. |
| `wer` | The word error rate it produced: word-level edit distance divided by the number of words. |
| `cer` | The character error rate it produced: character edit distance divided by the length of the text. |
| `effective_cer` | The character edit distance divided by the length of the words that were corrupted. |

The defaults are `target_wer=0.2` and `target_cer=0.05`.

!!! note "The targets are averages"
    Each call is random, so a single short text, such as one sentence, can land well away
    from the targets. Over many texts, or long documents, the averages match. See
    [WER and CER targeting](targeting.md) for how closely, and for combinations of WER and
    CER that cannot both be met.

## Reproducible output

Pass `seed` (a number, or a `random.Random`) to get the same corruption every time. The
engine keeps its own random number generator, so `random.seed()` does not affect it.

```python
a = CorruptionEngine.from_distributions(load_example_distribs(), seed=1)
b = CorruptionEngine.from_distributions(load_example_distribs(), seed=1)
assert a.corrupt_text(text) == b.corrupt_text(text)
```

## Line breaks and tabs

Line breaks, carriage returns and tabs are never corrupted by default, so the line
structure of a document survives. See
[Protected characters](how-it-works.md#protected-characters) to change this.

## Next steps

- To use error tables from your own OCR output, see
  [Learning tables from aligned text](learning-tables.md).
- To understand the errors it makes, see [How corruption works](how-it-works.md).
