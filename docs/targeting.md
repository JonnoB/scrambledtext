# WER and CER targeting

[`CorruptionEngine`][scrambledtext.CorruptionEngine] corrupts text to a target word error
rate (WER) and character error rate (CER). This page explains how, how closely the
targets are met, and which combinations cannot be met.

## How the targets are met

1. **Choose the words.** The engine splits the text into words, each with its trailing
   whitespace, and chooses `target_wer` × the number of words at random. The count is
   rounded at random, so short texts hit the target on average.
2. **Make sure each chosen word changes.** Each chosen word is corrupted given that at
   least one of its non-whitespace characters has an error. This is sampled exactly,
   without retrying. Its trailing whitespace is corrupted at its learned rate.
3. **Scale the error rate.** The engine finds one factor to
   [scale every character's error probability](how-it-works.md#scaling-the-error-rate) by,
   so that the expected number of edits in the chosen words, given that each changes,
   gives `target_cer` over the whole text. The expected edits include insertion runs.
4. **Measure.** The WER and CER returned are measured with the Levenshtein (edit)
   distance, at word and character level.

## How closely the targets are met

The table and chart below are produced from the bundled tables each time the
documentation is built. Each row is the average of many corruptions of a passage of
English prose.

--8<-- "generated/accuracy.md"

![Measured against target CER and WER](images/generated/targeting.png#only-light)
![Measured against target CER and WER](images/generated/targeting-dark.png#only-dark)

Points where the targets cannot both be met (see below) are left out of the chart.

Two effects move the measured values away from the targets:

- **The measured WER is above the target**, a little when the CER is low relative to the
  WER, and by much more when it is high. Edits to whitespace merge words
  (`the quick` → `thequick`) or split them, and each merge or split adds a word error.
  When the CER is high relative to the WER, the chosen words are so heavily corrupted that
  their spaces are often hit too: in the chart, a target WER of 0.2 with a CER of 0.2
  gives a measured WER of nearly twice the target. To keep the WER close to its target,
  keep `target_cer` at about a quarter of `target_wer` or less.
- **The measured CER can fall a little short at high error rates**, because neighbouring
  edits can overlap: a deletion next to an insertion is a single substitution in the edit
  distance.

## WER and CER are linked

Every changed word needs at least one edit, so a WER sets a minimum CER:

\[
\text{CER}_{\min} \approx \text{WER} \times \frac{\text{number of words}}{\text{number of characters}}
\]

English words average about 5.5 characters including the following space, so a WER of
0.2 needs a CER of at least about 0.04. If `target_cer` is below the minimum, the engine
raises a `RuntimeWarning` and keeps the WER, with about one edit per changed word.

At the other end, the chosen words can only hold so many errors. If `target_cer` is too
high for the number of words being changed, the engine raises a `RuntimeWarning` and uses
the highest error rate it can.

## Warnings

| Warning | Cause | What to do |
|---|---|---|
| `target_cer=… is below the minimum for target_wer=…` | Too few edits for the number of words to change. | Lower `target_wer` or raise `target_cer`. |
| `target_cer=… cannot be reached by changing … words` | Too many edits for the chosen words to hold. | Raise `target_wer` or lower `target_cer`. |
| `target_wer=… cannot be reached` | Too few words contain characters that can be corrupted. | Use text with more words, or tables that cover its characters. |

A target of 0 for either WER or CER leaves the text unchanged.

## Measuring WER and CER yourself

The edit-distance functions are part of the library, so you can score any text without
another dependency:

```python
from scrambledtext import character_error_rate, levenshtein, word_error_rate

reference = "the quick brown fox"
ocr_output = "the qu1ck brownfox"
print(character_error_rate(reference, ocr_output))  # 2 edits / 19 characters
print(word_error_rate(reference, ocr_output))       # 3 word edits / 4 words
print(levenshtein("kitten", "sitting"))             # 3
```

The WER returned by `corrupt_text` is computed separately for each group of words joined
by merges, so it takes time proportional to the length of the text. On heavily corrupted
text it can be very slightly above
[`word_error_rate`][scrambledtext.word_error_rate], whose whole-text alignment can find
coincidental matches between distant words.
