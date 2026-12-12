# How corruption works

Each character of the text passes, on its own, through a small Markov process whose
probabilities come from the [learned tables](learning-tables.md).

```mermaid
flowchart LR
    C(["character c"]) -->|correct| K["c"]
    C -->|substitute| S["s, drawn from<br/>substitutions of c"]
    C -->|delete| D["nothing"]
    C -->|insert| I["c, then x drawn from<br/>insertions of c"]
    S -.->|"insertion probability of s"| I2["s, then x drawn from<br/>insertions of s"]
    I -.->|"continuation of x"| R["… then y drawn from<br/>insertions of x"]
    I2 -.->|"continuation of x"| R
    R -.->|"continuation of y"| R
```

## The four outcomes

For a character `c`, the `conditional` table gives four probabilities that sum to 1:

- **Correct**: `c` passes through unchanged.
- **Substitute**: `c` is replaced by a character drawn from `substitutions[c]`, which may
  in turn be followed by insertions.
- **Delete**: `c` is removed.
- **Insert**: `c` is kept, and a run of characters is inserted after it.

## Insertion runs

The first inserted character is drawn from `insertions[c]`. After each inserted character
`x`, the `continuation` table gives the probability that the run carries on; if it does,
the next character is drawn from `insertions[x]`. Runs of junk such as `~~~` or `...` in
real OCR output are learned this way.

Tables saved before format version 2, including the bundled tables, have no continuation
table. For those, the inserted character's own insertion probability decides whether the
run carries on.

## Scaling the error rate

The learned tables have their own overall error rate. To reach a target CER, the engine
multiplies every character's total error probability (substitute + delete + insert) by one
common factor, keeping the split between the three kinds of error. Characters keep their
learned error rates relative to each other: if `l` is misread eight times as often as `e`
in the training text, it still is. No character's error probability goes above
`MAX_ERROR_RATE` (0.99), which also guarantees that insertion runs end.
[WER and CER targeting](targeting.md) explains how the factor is chosen.

## Unseen characters

A character that never appeared in the training text uses the `default` entries of the
tables. These are weighted by how often each character occurs in the training text, so an
unseen character behaves like an average character: it has the average error rate, and is
replaced by, or followed by, the characters that the OCR typically substituted or
inserted.

## Protected characters

Characters in `protected_chars` are passed through unchanged, with nothing inserted after
them. The default, `DEFAULT_PROTECTED_CHARS`, is the line break, carriage return and tab,
because tables learnt from line-aligned text have no statistics for them. To protect other
characters, or none:

```python
from scrambledtext import CorruptionEngine, load_example_distribs

tables = load_example_distribs()
engine = CorruptionEngine.from_distributions(tables, protected_chars="\n\r\t|")
engine = CorruptionEngine.from_distributions(tables, protected_chars=())
```

## The bundled tables

The bundled tables were learnt from English archival newspapers, the BLN600 and Overproof
collections. Two things follow from that:

- Characters that were rare in the newspapers and that the OCR often misread, such as
  curly quotes, accented letters and long dashes, have high error rates. Modern text that
  uses them will see them corrupted much more than plain letters.
- They were made with an earlier version of the library, so they have no continuation
  table.

To see how the bundled tables corrupt text at different error rates:

--8<-- "generated/examples.md"
