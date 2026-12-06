# Native baseline reproducibility

Job 14217486 completed three sequential H100 processes and a fourth observation-order control. Each passed full native checkpoint verification, two MBPP prefills, matched native continuation, baseline/instrumented/no-op/repeat agreement and restoration. No nonzero intervention ran in this study.

Processes 2 and 3 matched on the saved breakpoint, subsequent full-batch events, state fingerprints and watched observations. Process 1 diverged before the intervention breakpoint. At completed step 1, focus position 20 had an entropy of 0.16544338 versus 0.11373460 and a different acceptance decision. Its focus remained active at the step-7 observation horizon. The independent native reference stopped it at step 12, versus step 7 for processes 2 and 3. These are technical repeats of MBPP277 with its original batch and seed. [Validated workers and order control](../results/direction2/baseline/verification.json) · [Matched state and event comparisons](../results/direction2/baseline/comparison.json)

## Earlier full-dose workers

The two historical H100 full-dose workers have identical saved full gated-debugger completed-step-2 state/cache/trace identities and execution identities, but their baseline native continuations differ. The first saved floating-point and discrete differences occur at completed step 4 for focus member 2: 9 acceptance/post-sampling canvas positions, maximum entropy difference 0.128342688 and maximum difference between saved ranked top-k probability entries 0.040204346. The latter is a rank-array comparison, not a token-matched probability measurement; token-matched watched values are reported below. Step 5 adds 11 acceptance/canvas differences. Focus sampled-token IDs agree throughout; its stop remains step 7 and final native tokens agree.

Both historical H100 workers used **the same physical GPU**, UUID `GPU-090ff94e-aba7-d684-470e-c37d7d8bf3ab`, driver 550.54.14. Their recorded gate operation sequence, relevant environment/dependencies, effective JAX settings and cleanup policy agree. The selected later intervention differs, but its outcome cannot explain an earlier gate divergence without further evidence. The audit's phrase “separate execution histories” means separate process instances; it is not evidence of a different recorded gate path. Compiled executable byte identities were not saved.

| Original batch member | First active entropy difference | First active sampled-ID difference | First active acceptance difference | Native stop | Final native canvas0 tokens |
|---|---:|---:|---:|---|---|
| 0: MBPP133 | 32 | 37 | none | cap 48 in both | equal |
| 1: MBPP464 | none | none | none | adaptive 29 in both | equal |
| 2: MBPP277 | 4 | none | 4 | adaptive 7 in both | equal |
| 3: MBPP59 | 32 | 32 | 32 | cap 48 in both | 32 differing positions |

Each historical focus baseline matched its own native debugger trajectory. The cross-process comparison uses the same physical GPU and records different later acceptance decisions. The cause remains unresolved. [Active native comparisons](../results/direction2/baseline/historical_active_summary.json) · [Watched probability differences](../results/direction2/baseline/historical_deltas.csv)

[First-step diagnostic](DIRECTION2_FIRST_STEP.md)
