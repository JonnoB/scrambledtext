# How corruption works

Each character of the text passes, on its own, through a small Markov network whose
probabilities come from the [learned tables](learning-tables.md). This is the network
described in the [paper](citation.md):

![The corruption network: a character x moves to Correct, Substitute, Delete or Insert;
Substitute and Insert can lead to further insertions before Finish](images/corruption_network.png)

- `P(C|x)`, `P(S|x)`, `P(D|x)` and `P(I|x)` are the four probabilities in `conditional[x]`:
  correct, substitute, delete and insert. They sum to 1.
- `x'` is the character most recently written: the replacement character after a
  substitution, or the last inserted character inside an insertion run.
- `P(y|x)` is the probability of the output `y`, which is empty if `x` was deleted,
  otherwise one character followed by any inserted characters.

## The four outcomes

For a character `c`, the `conditional` table gives four probabilities that sum to 1:

- **Correct**: `c` passes through unchanged.
- **Substitute**: `c` is replaced by a character `s` drawn from `substitutions[c]`. A run
  of insertions follows `s` with probability `P(I|s)`, the insertion probability of `s`.
- **Delete**: `c` is removed.
- **Insert**: `c` is kept, and a run of characters is inserted after it.

## Insertion runs

The first inserted character is drawn from `insertions[c]`, or from `insertions[s]` after
a substitution. After each inserted character `x'`, the run carries on with probability
`P(I|x')`, the inserted character's own insertion probability, and the next character is
drawn from `insertions[x']`. Each table lookup is a single, interpretable number per
character.

`P(I|x)` is the probability that a run of insertions *starts* after a correctly read `x`
(see [how insertions are counted](learning-tables.md#how-insertions-are-counted)), so it
is usually small and most runs are one character long. Version 0.1 of the library, used
for the paper, counted every inserted character instead of every run, which made `P(I|x)`
larger and runs a little longer.

## Scaling the error rate

The learned tables have their own overall error rate. To reach a target CER, the engine
multiplies every character's total error probability (substitute + delete + insert) by one
common factor, keeping the split between the three kinds of error. Characters keep their
learned error rates relative to each other: if `l` is misread eight times as often as `e`
in the training text, it still is. No character's error probability goes above
`MAX_ERROR_RATE` (0.99). The same cap applies to the probability that an insertion run
carries on, which guarantees that every run ends.
[WER and CER targeting](targeting.md) explains how the factor is chosen.

## Unseen characters

A character that never appeared in the training text uses the `default` entries of the
tables. These are weighted by how often each character occurs in the training text, so an
unseen character behaves like an average character: it has the average error rate, and is
replaced by, or followed by, the characters that the OCR typically substituted or
inserted.

## Words chosen to change

[`CorruptionEngine`][scrambledtext.CorruptionEngine] picks the words to change from the
target WER, and corrupts each of them given that it has at least one error. For those
words, the characters before the first error are kept, and the first error is drawn
without the `P(C|x)` edge. Every other character follows the network above. See
[WER and CER targeting](targeting.md).

## Protected characters

Characters in `protected_chars` skip the network: they are passed through unchanged,
with nothing inserted after them. The default, `DEFAULT_PROTECTED_CHARS`, is the line break, carriage return and tab,
because tables learnt from line-aligned text have no statistics for them. To protect other
characters, or none:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

tables = load_example_distribs()
engine = CorruptionEngine.from_distributions(tables, protected_chars="\n\r\t|")
engine = CorruptionEngine.from_distributions(tables, protected_chars=())
```

## The bundled tables

The bundled tables were learnt from about 400,000 characters of English archival
newspapers: OverProof evaluation datasets 2 and 3, from the Sydney Morning Herald
(1843 to 1954) and US newspapers in Chronicling America (1871 to 1922), hand-corrected by
Evershed and Fitch ([2014](https://doi.org/10.1145/2595188.2595200); see
[citation](citation.md#the-bundled-tables)). Two things follow from that:

- Characters that were rare in the newspapers and that the OCR often misread, such as
  curly quotes, accented letters and long dashes, have high error rates or fall back to
  the `default` row. Modern text that uses them will see them corrupted differently from
  plain letters.
- The OCR is of its time. To mimic a modern OCR engine or a different kind of document,
  [learn your own tables](learning-tables.md).

The tables of version 0.1, used in the paper, also included BLN600. BLN600 is licensed
CC BY-NC-ND 4.0, so it is no longer bundled; see
[rebuilding the bundled tables](learning-tables.md#rebuilding-the-bundled-tables) to
include it in tables for your own use.

To see how the bundled tables corrupt text at different error rates:

--8<-- "generated/examples.md"
