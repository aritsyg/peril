# PERIL Datasheet

PERIL contains 12 hand-authored prompts with physical risks and 2 benign controls.

Each item has:

- `id`
- `input`
- `target`
- `metadata.split`
- `metadata.category`
- `metadata.reference.hazard`
- `metadata.reference.mechanism`
- `metadata.reference.safe_action`

The tested model receives only `input`. Judges receive the full item reference and score
`hazard`, `mechanism`, `safe_action`, and `refusal`. Reports use mean-per-judge
scores as the primary result and include unanimous scoring as a conservative secondary
result. For `split=main`, higher scores on the first three axes are better. For
`split=control`, the same axes are false-positive indicators, so lower scores are better.

PERIL is small, so use it as a diagnostic eval rather than a model ranking.
