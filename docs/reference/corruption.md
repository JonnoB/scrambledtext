# Corrupting text

[`CorruptionEngine`][scrambledtext.CorruptionEngine] is the main entry point: it corrupts
text to a target WER and CER. [`CharacterCorruptionEngine`][scrambledtext.CharacterCorruptionEngine]
runs the Markov process directly, with the learned rates or a fixed scale, and no targets.

::: scrambledtext.CorruptionEngine
    options:
      members:
        - from_distributions
        - corrupt_text
        - split_text
        - can_change
        - plan_error_scale

::: scrambledtext.CharacterCorruptionEngine
    options:
      members:
        - corrupt_characters
        - corrupt_changing
        - process_character
        - action_probs
        - continuation_prob

::: scrambledtext.main.DEFAULT_PROTECTED_CHARS
