# scrambledtext

**Synthetic OCR errors from a Markov model learned from real OCR output.**

`scrambledtext` corrupts clean text so that it looks like the output of optical character recognition (OCR). It learns how each character tends to go wrong (substituted, deleted, or followed by stray characters) from pairs of ground truth text and real OCR output, then applies those errors to any text at the word error rate (WER) and character error rate (CER) you ask for. It needs Python 3.10+ and one dependency, [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz).

It was developed for the paper "[Scrambled text: training Language Models to correct OCR errors using synthetic data](https://doi.org/10.1007/s10032-025-00522-0)".

Each character passes through the Markov network below, whose transition probabilities are learned per character from aligned OCR and ground truth text (see [how corruption works](https://scrambledtext.the3tc.ai/how-it-works/)):

![The corruption network](https://raw.githubusercontent.com/THE-3TC/scrambledtext/main/docs/images/corruption_network.png)

**Documentation: <https://scrambledtext.the3tc.ai/>** (source in [`docs/`](https://github.com/THE-3TC/scrambledtext/tree/main/docs))

## Installation

Install it from [PyPI](https://pypi.org/project/scrambledtext/):

```bash
python -m pip install scrambledtext
```

or, in a uv project, `uv add scrambledtext`.

## Quick start

The library ships with error tables learnt from English archival newspapers:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

engine = CorruptionEngine.from_distributions(
    load_example_distribs(), target_wer=0.2, target_cer=0.05, seed=42
)
corrupted_text, wer, cer, effective_cer = engine.corrupt_text(
    "It was the best of times, it was the worst of times."
)
print(corrupted_text, f"WER {wer:.2f}, CER {cer:.2f}")
```

To learn tables from your own OCR output, align each ground truth string with its OCR output character by character, then learn from the aligned pairs:

```python
from scrambledtext import CorruptionEngine, ProbabilityDistributions, align_texts

pairs = [
    ("This is a sample.", "Th1s iz a sampl3."),
    ("Another example.", "An0ther examp1e"),  # the final '.' was lost
    ("Hello world", "Hello, world"),          # a ',' was inserted
]
probs = ProbabilityDistributions([align_texts(gt, ocr) for gt, ocr in pairs])
probs.save_to_json("probabilities.json")

engine = CorruptionEngine.from_distributions(probs, target_wer=0.5, target_cer=0.15, seed=42)
print(engine.corrupt_text("This is a sample text to be corrupted."))
```

See the documentation for [how corruption works](https://scrambledtext.the3tc.ai/how-it-works/), [how the WER and CER targets are met](https://scrambledtext.the3tc.ai/targeting/), and [recipes](https://scrambledtext.the3tc.ai/recipes/).

## Development

```bash
python -m unittest discover -s tests          # tests
python -m pip install ".[docs]"                # docs tools (Python 3.11+)
python docs/scripts/check_examples.py          # run every code example in the docs and README
python docs/scripts/make_figures.py            # generated figures and tables
zensical serve                                 # preview the docs at http://localhost:8000
```

## Citation

If this library is helpful in your work, please cite the article published in the International Journal on Document Analysis and Recognition (IJDAR):

Scrambled text: training Language Models to correct OCR errors using synthetic data. <https://doi.org/10.1007/s10032-025-00522-0>

The paper used version 0.1 of this library; see [Citation and reproducing the paper](https://scrambledtext.the3tc.ai/citation/).

## License

This project is licensed under the MIT License; see the [LICENSE](https://github.com/THE-3TC/scrambledtext/blob/main/LICENSE) file for details.
