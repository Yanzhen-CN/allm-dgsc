# Does the full-dose quote edit move neighboring predictions?

The primary experiment repeats the eligible full-dose quote intervention on MBPP277 in three sequential fresh processes on one H100. Each process supplies its own paired baseline. Earlier H100 work recorded different native trajectories across processes, even with the same restored weights. These three technical repeats assess sensitivity to that variation on one prompt and seed.

## Results of job 14229213

**The neighboring predictions did not follow the quote in both directions in any of the three processes.** All three probes passed eligibility and validation. The pooled next-step fit favored a right shift after either edit. Individually, return and opening brace favored left after either edit, while newline favored right after either edit. The preselected MBPP248 and MBPP445 stage did not trigger. [Terminal validation](../results/direction2/paired-quote/validation.json) · [Directional margins](../results/direction2/paired-quote/neighbor_margins.png)

| Fresh process | Forward margin | Reverse margin | Adaptive stop, baseline / forward / reverse | Final focus canvas tokens and text |
|---|---:|---:|---|---|
| 1 | +0.000444 | −0.000245 | 7 / 6 / 6 | Identical |
| 2 | +0.000729 | −0.000245 | 7 / 6 / 6 | Identical |
| 3 | +0.000729 | −0.000245 | 7 / 6 / 6 | Identical |

All three processes had identical step-2 focus logits at rows 36–49, with quote probabilities 0.303099 at row 42 and 0.119349 at row 43. They produced two distinct full-batch breakpoint identities. Processes 2 and 3 matched each other. The intervention removed the requested source mass in both directions. The rounded destination gain was 0.318025 forward (0.014925 above request) and 0.114513 reverse (0.004836 below request). By step 6 the largest difference from each branch's baseline quote probability anywhere in the 14-row window was below 8e-9. These observations apply to one prompt and one seed. [Assessment](../results/direction2/paired-quote/assessment.json) · [Per-token scores and doses](../results/direction2/paired-quote/direction_details.csv)

Across all three processes, the forward edit changed step-3 sampled token IDs at unedited rows 36 and 44. The reverse edit changed the sampled ID at row 36. All twelve unedited watched rows retained their baseline acceptance decisions and canvas tokens at that step. The focus reached its adaptive stop one denoising step earlier under both edits. Each unchanged full batch ran to the 48-step cap. The edited traces end at the focus stop, so they provide no paired full-batch runtime measurement. [Observed steps and token changes](../results/direction2/paired-quote/secondary_checks.json)

All three sets of native and restoration controls passed. All three unchanged full batches reached step 48. Each edited focus stopped at step 6 with the same final canvas and text as its own baseline. These data give no paired full-batch timing.

## Inputs and controls

The original four cases are MBPP133, MBPP464, MBPP277 and MBPP59 in that order. The focus index is 2 and the seed is 100008. At completed step 2, move the full available quote-token mass (ID 12234) from row 42 to 43 or from 43 to 42. Both rows must be editable with finite quote logits, the focus must be active and the quote probability must be at least 0.01 in each row. Save every skip. The eligibility thresholds are development choices.

The loading validator first restores the native BF16 checkpoint and generates on the original batch. Each scientific worker loads the weights once, passes the GSM checkpoint gate, compares two fresh MBPP prefills including full state, cache and trace, and verifies traced and untraced native generation and unchanged-breakpoint continuation on the matched 256-token canvas. A third fresh prefill supplies the probe. The five branches share the breakpoint and RNG. Baseline versus no-op and forward versus repeated-forward must agree, the edit must be isolated to its two rows, and state, trace and cache identity must be restored. The supervisor checks saved artifacts and the focus baseline against the native trace from the same process. A failed control stops collection.

## Frozen measurement and decision

Measure the next model prediction at completed step 3. For each of three non-anchor tokens (return 2060, opening brace 642 and newline 107), compare the spatial pattern against its own baseline at positions 37–40 and 45–48. Both the measured row and its baseline neighbors on either side fall in the unedited portion of the watched window. The primary score excludes the imposed edit. The full saved traces also show the edited rows and subsequent observations.

For each token, subtract the mean across the eight positions from each profile. For direction `k` equal to +1 (right) or −1 (left), fit a single fraction from 0 to 1 interpolating between baseline `B(x)` and shifted baseline `B(x-k)`. Minimize squared probability error over all 24 entries. The signed margin is the smaller RMSE of the unshifted and best opposite-direction fits minus the intended-direction RMSE. Positive values favor the intended direction. Save each token's scores, fitted fractions, all three full-template distances, raw probability differences and actual mass removed and received. The two dose directions can move different amounts. The 1e-12 probability-unit tolerance handles numerical ties.

Proceed to the two conditional prompts only when all three primary slots are accounted for, at least two were eligible, every eligible process passed its controls, and both directions favored the requested shift in every eligible process. This is a descriptive threshold for using the remaining allocation. Raw margins indicate the magnitude of any preference. A common fitted direction can be driven by one token, so inspect the individual token profiles before describing coherent following.

Secondary observations are native focus stop steps, final decoded canvas 0, and sampled-token, acceptance and canvas differences. Each branch requests up to five follow-ups and retains the native stop. Missing follow-ups are censored. A difference in denoising steps alone does not measure elapsed-time improvement. The prior archived format check is outside all new denominators.

## Conditional prompts

The next four-member MBPP batch in the repository's seeded case order is MBPP248, MBPP445, MBPP273 and MBPP238. Preselect the first two focus cases (indices 0 and 1), with seed 100009 and all four members present. The pinned public sanitized data reproduced the archived original four dictionaries and order exactly. Full inputs, reference digest and selection seed are archived before submission. Apply the same position, dose, eligibility rules and measure. Each case gets its own matched native gate. An ineligible case occupies its assigned slot. If the primary rule does not trigger, collection ends after MBPP277.

[Frozen configuration](../configs/direction2_paired_quote.json)
