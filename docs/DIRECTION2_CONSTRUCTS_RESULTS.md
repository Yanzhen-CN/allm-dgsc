# Whole-conditional movement and identifier binding

The completed measurements here concern constructed inputs and historical, unedited generations. Fresh native denoising after a whole-statement move remains unmeasured. [Terminal H100 outcome and archived screen](DIRECTION2_CONSTRUCTS_OVERNIGHT.md)

## What has been measured

Both imposed whole-statement moves displace the original conditional exactly six native token positions. Both preserve the return statement and pass all three fixed function examples for their prompt in the repository’s isolated evaluation harness. The keyword-plus-declaration input fails the clipping test suite on both prompts. These tests evaluate the prepared code before any new denoising.

| Prepared input | Lower clip | Upper clip |
|---|---|---|
| Original scaffold and self-copy | Pass | Pass |
| Complete conditional plus declaration | Pass, 14 canvas IDs changed | Pass, 15 canvas IDs changed |
| Keyword plus declaration | Fails tests, 6 IDs changed | Fails tests, 6 IDs changed |
| Only copy the complete conditional | No parseable target function | No parseable target function |
| Only write the declaration | Fails tests | No parseable target function |

The complete and keyword arms share the same filler. Their different write counts and initial code validity matter when interpreting any difference after denoising. The separate component arms show the effect of each write on its own. [Prepared code and isolated function checks](../results/direction2/constructs/cpu-preflight/preflight.json)

An unchanged archival MBPP batch yielded **0/4 prompts** with a complete eligible conditional visible at an active step from 2 through 8 under the registered natural-block rule. Three terminal canvases had a parseable function. The fourth did not. The archival screen ran after both new conditional experiments were registered and before new GPU collection.

## A conditional that emerges later in native generation

Across three historical processes on the same four MBPP prompts, one prompt produced a token-aligned conditional in two processes. In both, MBPP464’s `check_value` generated the same ten-token early return. The first denoiser sample of the whole block preceded the first accepted, emitted block by 11 and 9 steps. The intact block did not appear at any of the twelve checked alternative offsets within six rows of its final location. [Native trajectories](../results/direction2/constructs/archive-windows/trajectories.csv) · [Availability plot](../results/direction2/constructs/archive-windows/availability.png)

| Historical process | First full sample | First fully accepted emission | Last native step | Earliest AST-preserving relocation opportunity through step 32 |
|---|---:|---:|---:|---|
| 1 | 6 | 17 | 48 | None |
| 2 | 9 | 18 | 24 | 23 |
| 3 | — | — | 18 | Registered conditional absent from terminal function |

These are unchanged historical generations of one prompt. They identify an active breakpoint for a prospective test. They provide no causal estimate of moving the block. A separate registration added this case after the primary experiments, subject to remaining allocation time. [A6000 eligibility by native step](../results/direction2/constructs/archive-windows/late-eligibility.json)

At the eligible historical step 23, the CPU replay moved the ten native conditional tokens from rows 92–101 to 98–107 and wrote `dummy = 0` into rows 92–97. The resulting complete function preserved the original function AST apart from that unused assignment and passed all three published examples. The keyword-plus-declaration control produced no parseable target function. The original generated function and the whole-block edit both returned `False` for an empty dictionary. The reference implementation returned `True`. All three published examples use a nonempty dictionary, so they miss this disagreement. These are measurements on the imposed input, before the model has a chance to retain or rewrite it. [Step-23 static move and example checks](../results/direction2/constructs/archive-windows/mbpp464-static.json)

The historical model was already confident in the original ordering by step 23. All ten source tokens ranked first at their original rows, with mean probability 0.9999991. Of the 16 proposed block and filler positions, three already contained their intended token. For the nine block positions that actually needed a new token, the intended tokens had a mean probability between 3.409 and 3.428 × 10⁻⁸ under the unedited native prediction. For the four filler positions that needed a new token, the mean was at most 1.75 × 10⁻¹². All 13 rows accepted their native samples at steps 23 and 24. None sampled the proposed replacement, and step 24 was the native stop. Missing top-16 probabilities are bounded above by each row’s 16th probability. This one trace identifies a demanding late test. The fresh intervention measures whether presenting the complete edited canvas can overcome that existing prediction. [Per-row native support](../results/direction2/constructs/archive-support/rows.csv)

![Baseline support at original and proposed token positions](../results/direction2/constructs/archive-support/placement.png)

## Size of the input perturbation

The CPU analysis read the BF16 input embedding table once and verified every byte against the historical on-device checkpoint hash. For each arm, the measurement sums squared differences between the original and edited token vectors across the same canvas positions and takes the square root. The complete edit changed the lookup input **1.53–1.63 times as much** as the keyword-plus-declaration edit. A larger continuation effect from the complete edit would therefore admit an explanation based on perturbation size. [Lookup norms and table identity](../results/direction2/constructs/embedding-dose/result.json)

| Code | Changed rows, whole / keyword | Lookup norm, whole / keyword | Whole-to-keyword ratio | Closest shuffled control’s norm error |
|---|---:|---:|---:|---:|
| Lower clip | 14 / 6 | 8.241 / 5.301 | 1.555 | 0.063% |
| Upper clip | 15 / 6 | 8.609 / 5.615 | 1.533 | 0.001% |
| Native MBPP464 guard | 13 / 5 | 8.069 / 4.960 | 1.627 | 0.009% |

The declaration accounts for 34% of the combined squared norm in each clipping fixture and 29% in MBPP464. Its write positions and the block destination are disjoint. For all three inputs, a deterministic shuffle preserved width, token multiset, whitespace slots, filler and actual changed-row count while breaking the conditional and closely matching the original edit’s norm. These shuffled inputs are available for a follow-up that tests whether the meaningful order matters. The current GPU suite uses the preregistered component and keyword controls. [Arm measurements](../results/direction2/constructs/embedding-dose/arms.csv)

## Separating Python syntax from the intended computation

All three closest shuffles produced unparseable functions. A second CPU experiment compared the shifted block with grammatical variants. Reversing just the comparison sign left the filler, block width and exact changed positions identical to the intact move in both clipping tasks. The input-embedding norm changed by 0.23% in the lower clip and 0.26% in the upper clip. This grammatical control failed two of three lower-clip examples and all three upper-clip examples. The intact move passed all six. All cases used the same native embedding table and repository function harness. [Grammatical controls and isolated tests](../results/direction2/constructs/grammar-controls/summary.json)

| Edited predicate | Lower clip, examples passed / relative norm change | Upper clip, examples passed / relative norm change |
|---|---:|---:|
| Original condition moved intact | 3/3 · reference | 3/3 · reference |
| Reverse the comparison sign | 1/3 · −0.23% | 0/3 · +0.26% |
| Swap operands, keep the original sign | 1/3 · −1.24% | 0/3 · +6.56% |
| Swap operands and reverse the sign to keep the meaning | 3/3 · −1.52% | 3/3 · +6.81% |

Both operand-swapped upper-clip variants changed one extra row and exceeded the registered 5% norm tolerance. The lower-clip operand swap with the original sign preserved the exact token multiset as well as the changed positions. These comparisons characterize the prepared programs. If the fresh denoiser retains the intact move, the smallest follow-up is to compare it with the single-sign reversal. Both variants are valid Python, and the two example suites distinguish which variant computes the requested function. [Frozen control criteria](../results/direction2/constructs/grammar_control_plan.json)

## Native generation attempts

The two L40S attempts restored the checkpoint but failed in the original MBPP generation. On retry, synchronization located the CUDA graph error before token decoding. A two-A6000 attempt also restored the checkpoint, then timed out before returning native tokens. Neither hardware comparison establishes the cause. These attempts produced zero intervention branches. [Cross-placement native checks](../results/direction2/constructs/native_validation.json)
