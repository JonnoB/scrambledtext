# Changelog

## 0.2.0 (2026-12-14)

A review of the library fixed several bugs, made the WER and CER targets accurate, and
added tests and documentation. **Output for a given seed and settings differs from 0.1**,
so results will not exactly match those of the paper's code.

### Breaking changes

- `random.seed()` no longer controls the output. Pass `seed=` to the engine instead.
- The defaults are now `target_wer=0.2` and `target_cer=0.05`.
- A WER implies a minimum CER; lower targets raise a warning (see
  [WER and CER targeting](targeting.md#wer-and-cer-are-linked)).
- `ProbabilityDistributions` requires aligned texts; use `load_from_json` or
  `load_example` to load saved tables.
- `CorruptionEngine` no longer subclasses `CharacterCorruptionEngine`.
- `modify_and_renormalize_probs` was removed; see `scale_error_probs`.
- Python 3.10 or later is required.
- [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) is now a dependency.

### Packaging

- Published on PyPI: `pip install scrambledtext`.
- The repository moved to [THE-3TC/scrambledtext](https://github.com/THE-3TC/scrambledtext),
  and the package to a `src/` layout, built with `uv_build`.

### Fixed

- `import scrambledtext` failed on Python 3.12+ without setuptools.
- `load_example_distribs()` pointed at a file that does not exist.
- Deleted characters were missing from the denominator of the conditional probabilities.
- Insertion runs were counted once per inserted character, giving probabilities above 1,
  and an insertion after a substitution was counted twice.
- Insertion runs of two or more characters dropped the original character. Runs still
  follow the paper's network: after each inserted character `x'`, the run carries on with
  probability `P(I|x')`, now capped at `MAX_ERROR_RATE` so that every run ends.
- `corrupt_text` crashed on empty text and on `target_wer=0`, and dropped leading
  whitespace.
- A word chosen to change could come out unchanged when its error was whitespace inserted
  after its last character.

### Changed

- CER targeting scales each character's learned error probability by one common factor,
  chosen from the expected number of edits, instead of giving every character the same
  correct rate.
- Every word chosen for corruption now changes.
- The returned WER and CER are measured with the edit distance.
- Tables for unseen characters are weighted by character frequency.
- The bundled tables were rebuilt with the corrected estimator, from OverProof evaluation
  datasets 2 and 3 only, with words hyphenated across lines rejoined (OverProof's ground
  truth puts the whole word on the first line, which counted as errors) and junk moved to
  its own table. BLN600 is no longer included because of its CC BY-NC-ND licence;
  `scripts/build_tables.py` can add it to tables for your own use.

### Added

- `seed`, `protected_chars`, `CorruptionEngine.from_distributions`,
  `ProbabilityDistributions.load_example` and `gap_char`.
- `format_version` in saved tables. Version 2 marks tables whose insertion probability
  counts runs rather than inserted characters.
- `levenshtein`, `character_error_rate` and `word_error_rate`.
- `load_example_ocr`: real Tesseract OCR of 358 text boxes from 19th-century periodicals,
  with their NCSE v2 transcriptions (CC BY 4.0), for testing OCR correctors.
- An example that trains and evaluates an OCR corrector with the Hugging Face libraries
  (`examples/ocr_correction`).
- `align_texts`, which aligns ground truth and OCR text for `ProbabilityDistributions`,
  replacing the unmaintained genalog library.
- A second, optional pass for OCR junk, the runs of marks read from specks and rules:
  `JunkDistributions` learns where junk appears and what it looks like from aligned lines,
  and `JunkInserter` adds it to text. A junk table learnt from the same OverProof data is
  bundled (`load_example_junk`).
- Tests, continuous integration and this documentation.

## 0.1

The version used for the paper.
