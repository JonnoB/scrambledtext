# Error tables

[`ProbabilityDistributions`][scrambledtext.ProbabilityDistributions] learns the error tables
from aligned text, and saves and loads them. The functions below load the bundled tables
and work with individual rows.

::: scrambledtext.ProbabilityDistributions
    options:
      members:
        - save_to_json
        - load_from_json
        - load_example
        - calculate_joint_probabilities
        - update_counts

::: scrambledtext.load_example_distribs

::: scrambledtext.load_example_ocr

::: scrambledtext.scale_error_probs

::: scrambledtext.frequency_weighted_defaults

::: scrambledtext.main.MAX_ERROR_RATE

## Table types

::: scrambledtext.main.ProbRow

::: scrambledtext.main.ConditionalTable

::: scrambledtext.main.DistributionTable
