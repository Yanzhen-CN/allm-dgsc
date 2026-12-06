# Prefix-aligned conditional relocation

Job 14271922 has 4/4 validated layout comparisons on one prompt and one seed. Eligibility skips: 0. Decision: `no_aligned_retention`.

| Worker | Layout | Block tokens emitted at target (of 12) | Filler tokens emitted (of 6) | Full edit / scaffold end | Final text equals scaffold |
|---|---|---:|---:|---|---|
| 1 | row_zero | 0 | 0 | 5 / 4 | True |
| 1 | native_prefix | 11 | 1 | 4 / 4 | True |
| 2 | native_prefix | 11 | 1 | 4 / 4 | True |
| 2 | row_zero | 0 | 0 | 5 / 4 | True |

Counts refer to the first native follow-up. A missing worker or eligibility skip provides no treatment outcome. Workers repeat the same prompt. Final function checks use the isolated fixture examples.
