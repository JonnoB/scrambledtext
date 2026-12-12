# scrambledtext

**Synthetic OCR errors from a Markov model learned from real OCR output.**

`scrambledtext` corrupts clean text so that it looks like the output of optical character
recognition (OCR). It learns how each character tends to go wrong (substituted, deleted, or
followed by stray characters) from pairs of ground truth text and real OCR output. Then it
applies those errors to any text, at the word error rate (WER) and character error rate
(CER) you ask for.

It was built to make training data for language models that correct OCR errors, for the
paper [*Scrambled text: training Language Models to correct OCR errors using synthetic
data*](citation.md). It depends only on the Python standard library.

```python
from scrambledtext import CorruptionEngine, load_example_distribs

engine = CorruptionEngine.from_distributions(
    load_example_distribs(), target_wer=0.2, target_cer=0.05, seed=42
)
corrupted_text, wer, cer, effective_cer = engine.corrupt_text(
    "The quick brown fox jumps over the lazy dog."
)
print(corrupted_text)
```

--8<-- "generated/index_example.md"

## What it does

- **Learns error tables** from character-aligned text: for each character, how likely it is
  to be read correctly, substituted, deleted, or followed by inserted characters, and what
  it is replaced with.
- **Corrupts text to a target WER and CER**, keeping the learned differences between
  characters: a character that the OCR often misreads stays more error prone than one it
  rarely does.
- **Reports the WER and CER it produced**, measured with the edit distance.
- **Ships with tables** learnt from English archival newspapers, so you can start
  straight away.

## Where next

- [Getting started](getting-started.md): install it and corrupt your first text.
- [Learning tables from aligned text](learning-tables.md): build tables from your own OCR
  output.
- [How corruption works](how-it-works.md): the Markov process behind the errors.
- [WER and CER targeting](targeting.md): how the targets are met, and their limits.
- [Recipes](recipes.md): making training data, reproducibility and more.
