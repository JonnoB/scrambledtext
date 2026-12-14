# scrambledtext

**Fine-tune post-ocr correction models from synthetic OCR errors generated using a Markov model.**

`scrambledtext` takes clean text and corrupts it to look like the output of optical character recognition (OCR). It learns character corruption probabilities (insertion, deltion or substition), from paris from pairs of ground truth text and real OCR output. It then applies those errors to any text, at a specified word error rate (WER) and character error rate (CER). 

`scrambledtext` was built to make training data for language models that correct OCR errors, for the paper [*Scrambled text: training Language Models to correct OCR errors using synthetic data*](https://doi.org/10.1007/s10032-025-00522-0). Its one dependency is [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz).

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

- **Aligns** ground truth and OCR text character by character.
- **Learns error tables** from the aligned text: for each character, how likely it is to be read correctly, substituted, deleted, or followed by inserted characters, and what  it is replaced with.
- **Corrupts text to a target WER and CER**, keeping the learned differences between characters.
- **Reports the WER and CER it produced**, measured with the edit distance.
- **include pre-made corruption tables** learnt from English archival newspapers, for immediate use.

## The corruption network

Each character passes through this Markov network. The transition probabilities are learned, per character, from aligned OCR and ground truth text; [How corruption works](how-it-works.md) explains each edge.

![The corruption network: a character x moves to Correct, Substitute, Delete or Insert; Substitute and Insert can lead to further insertions before Finish](images/corruption_network.png)

## Next steps

- [Getting started](getting-started.md): install it and corrupt your first text.
- [Learning tables from aligned text](learning-tables.md): build tables from your own OCR
  output.
- [How corruption works](how-it-works.md): the Markov process behind the errors.
- [WER and CER targeting](targeting.md): how the targets are met, and their limits.
- [Recipes](recipes.md): making training data, reproducibility and more.
- [Training an OCR corrector](training-a-corrector.md): fine-tune a language model on
  `scrambledtext` data, end to end.
