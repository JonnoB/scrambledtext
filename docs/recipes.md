# Recipes

## Make training data for OCR correction

To train a model that corrects OCR errors, pair each clean text with a corrupted copy.
Varying the error rate from text to text gives the model a range of difficulty. One engine
can be reused, and its targets changed between calls:

```python
import random

from scrambledtext import CorruptionEngine, load_example_distribs

clean_texts = [
    "It was the best of times, it was the worst of times.",
    "Call me Ishmael. Some years ago, never mind how long precisely.",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
]

engine = CorruptionEngine.from_distributions(load_example_distribs(), seed=0)
levels = random.Random(0)

pairs = []
for clean in clean_texts:
    engine.target_cer = levels.uniform(0.05, 0.2)
    engine.target_wer = min(1.0, engine.target_cer * 3)  # keep the WER/CER combination reachable
    corrupted, wer, cer, _ = engine.corrupt_text(clean)
    pairs.append({"input": corrupted, "target": clean, "wer": wer, "cer": cer})

for pair in pairs:
    print(f"{pair['cer']:.2f}  {pair['input']}")
```

Setting the WER from the CER keeps every combination above the
[minimum CER for a WER](targeting.md#wer-and-cer-are-linked). Record the measured `wer`
and `cer` with each pair: they are the real error rates of that text, and are useful for
evaluating a model by difficulty.

## Reproducible datasets

An engine created with a `seed` gives the same sequence of corruptions every time, as long
as it corrupts the same texts in the same order with the same targets. To make each text
reproducible on its own, whatever order the texts are processed in, give each text its
own seed:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

tables = load_example_distribs()
texts = {"doc-001": "The first document.", "doc-002": "The second document."}

corrupted = {
    doc_id: CorruptionEngine.from_distributions(tables, seed=doc_id).corrupt_text(text)[0]
    for doc_id, text in texts.items()
}
```

The seed can be any value `random.Random` accepts, such as a document ID. Creating an
engine is cheap, but it rebuilds its planning cache, so for large datasets prefer one
engine with a fixed processing order.

## Score real OCR output

The same edit-distance functions that the engine uses can score real OCR output against
its ground truth:

```python
from scrambledtext import character_error_rate, word_error_rate

ground_truth = "The Spiritualist, a record of the progress of the science."
ocr_output = "Tbe Spiritua1ist, a rec0rd of tlie progress of the scieuce."

print(f"CER {character_error_rate(ground_truth, ocr_output):.3f}")
print(f"WER {word_error_rate(ground_truth, ocr_output):.3f}")
```

Measuring your real OCR output this way tells you which `target_wer` and `target_cer` to
use for synthetic data that matches it.

## Find the characters your OCR gets wrong most

```python
from scrambledtext import ProbabilityDistributions, scale_error_probs

probs = ProbabilityDistributions.load_example()
common = [c for c, p in probs.character_distribution.items() if p > 0.001]
error_rate = {c: 1 - scale_error_probs(probs.conditional[c], 1)["correct"] for c in common}

for char, rate in sorted(error_rate.items(), key=lambda item: -item[1])[:10]:
    print(repr(char), f"{rate:.1%}")
```

`scale_error_probs` with a scale of 1 normalises a row, so it also works for tables whose
rows do not sum exactly to 1, such as tables saved by version 0.1.

## Protect more characters

To keep some characters intact, such as the column separator of a table, add them to
`protected_chars`:

```python
from scrambledtext import DEFAULT_PROTECTED_CHARS, CorruptionEngine, load_example_distribs

engine = CorruptionEngine.from_distributions(
    load_example_distribs(),
    target_wer=0.3,  # the lone "|" separators cannot change, so keep the WER modest
    target_cer=0.1,
    protected_chars=DEFAULT_PROTECTED_CHARS | {"|"},
    seed=0,
)
print(engine.corrupt_text("| Name | Price |\n| Tea | 2d |\n| Coffee | 3d |")[0])
```
