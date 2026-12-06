# Expired H100 job 14245019 and retrospective MBPP464 eligibility

Slurm closed job **14245019** as `DEADLINE` at 01:15:29 EST on December 4, 2026. It received **zero GPU time**. Neither worker started. No fresh loading gate, native generation, conditional move or binding intervention ran. The frozen panel therefore contributed **0 of 4 prepared comparisons** and zero follow-up steps. [Terminal accounting](../results/direction2/constructs/h100-attempt/accounting.txt) · [Worker closure](../results/direction2/constructs/h100-attempt/closure.json) · [Panel denominators](../results/direction2/constructs/h100-attempt/validation.json) · [Window outcome](../results/direction2/constructs/h100-attempt/outcome.json)

| Frozen comparison | Measured / planned process–prompt pairs |
|---|---:|
| Prepared conditionals, `clip_low` and `clip_high` | 0 / 4 |
| Native conditional with reserved space | 0 / 2 |
| Late native MBPP464 conditional | 0 / 2 |
| Naturally occurring identifier bindings | 0 / 4 |
| Deliberately ambiguous identifier bindings | 0 / 4 |

The frozen seven-arm comparison shifts a complete conditional six token positions to the right and writes `dummy = 0` into the vacated prefix. A later allocation, **14257752**, ran both prompts in both workers. None of those four full edits survived the first native step. The table above records only the expired attempt. [Registered construct design](DIRECTION2_CONSTRUCTS.md) · [Completed H100 experiment](DIRECTION2_CONSTRUCTS_RESULTS.md)

## Retrospective screen on three H100 processes

In all three original MBPP464 generations from H100 job 14229213, `check_value` ended with `return all(...)` and contained no `if` statement. The registered ten-token spelling of `if not d:` and its indented `return False` never appeared anywhere in a denoiser sample or emitted canvas during an active step. Hence **0 of 3** processes offered an eligible breakpoint. The six-token space requirement could only be evaluated after finding the specified block. All three processes use the same prompt and seed. [Registered screen and input hashes](../results/direction2/constructs/h100-screen/protocol.json) · [Checks and terminal functions](../results/direction2/constructs/h100-screen/summary.json)

| Archived H100 process | Native stop | First full sample | First fully accepted emission | Eligible steps |
|---|---:|---|---|---|
| 1 | 24 | None | None | None |
| 2 | 29 | None | None | None |
| 3 | 29 | None | None | None |

The screen covers 82 active process-steps. Of the 72 scheduled eligibility checks across steps 9–32, 55 were active and 17 fell at or after native stopping. In the earlier A6000 archive the same prompt had a terminal conditional in two processes and a qualifying relocation in one, at step 23. These are separate retrospective availability measurements. The prepared `clip_low` and `clip_high` experiments explicitly supply their conditional at the breakpoint. [Per-step records](../results/direction2/constructs/h100-screen/steps.csv) · [Earlier A6000 screen](DIRECTION2_CONSTRUCTS_RESULTS.md)

![Eligibility of the registered block at steps 9 through 32 in each archived process](../results/direction2/constructs/h100-screen/eligibility.png)

The 0/3 H100 eligibility count describes the availability of the registered block in one unedited prompt. The later four prepared comparisons each supplied a source block at the breakpoint. [Screen implementation](../scripts/direction2_screen_archived_h100.py) · [Prepared comparison outcomes](../results/direction2/constructs/h100-14257752/next-test.json)
