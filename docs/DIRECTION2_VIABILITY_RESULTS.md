# Direction 2 viability study

**Pause the one-position quote-steering experiment.** The native checkpoint accepted an accurately dose-matched left/right quote edit on MBPP277. Its physical zero-dose control reproduced the baseline. Both real edits briefly changed probabilities at untouched neighbors, but both favored the same spatial direction and both ended with byte-identical focus text at the same denoising step. The evidence for steering repeated identifiers is narrower and worth an independent test. [Raw-export revalidation](../results/direction2/viability/native/validation.json)

## Native evidence from the earlier runs

All nine saved five-branch probes passed their recorded native checks and the available saved baseline/no-op and forward/repeat comparisons. All nine come from MBPP277. They include different anchors, doses, steps and hardware sessions, plus three fresh H100 full-quote repetitions. At the first subsequent model prediction, zero of nine favored the requested spatial shift in both directions on unedited positions. This count includes technical repetitions. [Archived fits](../results/direction2/viability/archived_analysis/archived_responses.csv) · [Fit margins](../results/direction2/viability/archived_direction_margins.png)

In the H100 quote repetitions, forward and reverse added approximately 0.3180 and 0.1145 anchor probability at their respective destinations. Both edits favored a rightward pooled neighborhood fit. The centered, direction-sensitive component had RMS 0.0186–0.0191 in probability units. Its cosine with the ideal shift gradient was 0.0037–0.0139. The direction-insensitive component was larger, at RMS 0.0233–0.0239. The focus finished with the same canvas. The earlier stop saved one focus denoising step. Wall-clock speedup was unmeasured.

A separate score check injected known fractional spatial translations into the saved native baseline profiles on the eight unedited measurement positions. Across the six ordered pairings of three technical replicates, the score flagged both directions in 0/6 pairings with no injected shift and 6/6 at the smallest tested mixture, 0.01 of a one-position template shift. These six comparisons reuse one prompt and quantify sensitivity to the constructed shape on its observed profiles. [Score sensitivity](../results/direction2/viability/score_sensitivity/summary.json)

## A different propagation effect on the same prompt

The analysis tracked the two occurrences of the key variable and three occurrences of the value variable in every archived positional probe. A static parse identified the complete dictionary comprehension inside each baseline canvas even where a later assertion was truncated. The original five token indices matched the variable roles in 8 of 18 directional comparisons. In the other ten the comprehension started three tokens later. An additional retrospective analysis located each role in its own baseline, then compared it with a control position at the same distance on the other side of the edit. All 18 comparisons reached a native focus stop in both branches.

At the first follow-up, **10/18 directional branches** changed at least one sampled variable token. **0/18** changed acceptance or emitted a different canvas token at any of the five sites on that step. Only two branches reduced the short-name probability at all five sites while also beating the distance controls in that direction. Both ended with unchanged names. The remaining sixteen had mixed or unresolved early changes. Six of the eighteen comparisons had long variable names in their final baseline, and twelve already had short names. All comparisons use one prompt. [Role-aligned events](../results/direction2/viability/positional_roles_aligned/position_events.csv)

**1/18 directional branches changed the final canvas.** The known forward half-dose `return` edit at step 2 changed exactly five tokens, consistently renaming `key/value` to `k/v`. The mean first-follow-up increase in short-name probability at the five sites, after subtracting the distance controls, was 0.14158–0.14159. Four sites first sampled different names at step 4. All five emitted the new names by step 5. The five sites had identical acceptance decisions in the baseline and edited traces throughout this continuation. Other token and acceptance changes elsewhere at steps 3–4 disappeared by step 5. Both branches stopped at step 6 with identical tokens everywhere outside the five variable uses. This is a persistent content change at unedited sites from a two-row positional intervention. The size of the change across other prompts and its functional consequences remain open. [Five-token rename](../results/direction2/viability/positional_roles_figure/rename_trajectory.json) · [Role responses](../results/direction2/viability/positional_roles_figure/role_response.png)

An older, selected MBPP277 case had a known variable-renaming effect. The analysis compared four archived branches, verified their file checksums and matched their saved pre-edit fields through step 2. One intervention set the SC distribution at three value-variable positions to `v`. The comparator reinforced the original name at the same three sites with the same mixing coefficient. At step 3, the mean probability of the two spellings of `k` increased by **0.95304** at the two unedited key-variable sites. At three other recorded sites exactly the same distance from the edits, the mean change was between −1.70 × 10⁻⁷ and −1.13 × 10⁻⁷. These bounds account for tokens absent from the saved top list.

Both key sites changed their sampled token, with zero changes in acceptance or emitted canvas tokens there on that step. The two focus continuations stopped at step 5. The same edited locations and coefficient control for site selection and intervention count. Their actual embedding displacements can differ. This was a retrospective check of one known case with three SC content edits. It supports testing spatially separated positions that share a program role. The single-position translation hypothesis has its own evidence above. [Archived semantic control](../results/direction2/viability/semantic_specificity/summary.json)

## Are independent code examples ready for a role test?

A baseline-only screen used all four original prompts in three archived H100 processes. The screen required a single-token variable binding with two other uses in the same generated function, an equally distant control for each, and an unaccepted binder at step 2. The original name and the same alternative each needed at least 0.01 recorded probability at the binder and at one of the two uses. This threshold used the observed top 16 and can miss smaller or unrecorded alternatives.

**0/3 additional prompts qualified.** MBPP133 had a suitable binding and controls, but the original binder lacked the stipulated support. It also changed from `num` in one final baseline to `n` one token later in the other two. MBPP464 had no eligible repeated binding in its generated function. MBPP59 had no suitable mirrored controls in one process and no complete function in the other two first canvases. MBPP277 was the only match across all three processes. Its binder `v` at 53 and the candidate `value` occurred with sufficient baseline support for a test using untouched sites 49 and 60 and controls 57 and 46. The weakest process score was 0.02856. These were twelve unedited observations of four prompts. The three independent prompts have no measured steering outcome from this screen. [Identifier eligibility](../results/direction2/viability/role_feasibility_endpoints/summary.json)

## Can BF16 store the requested intervention?

The CPU experiment used the original checkpoint's full-vocabulary logits saved at rows 42 and 43. It included the original four prompts, completed steps 1 and 2 and three historical processes. It tested the fixed quote and the most strongly supported shared identifier separately. Of 48 candidate observations, 25 met baseline support, comprising 16 distinct row-pair/anchor inputs and nine prompt/step/anchor-arm combinations. Zero of the 25 met the matched-dose and sham criteria in the original representation at the single common request. All 25 met them after subtracting each edited row's maximum before BF16 storage. Across those observations, the largest row-wise total variation from the original probability distribution under zero-dose centering was 8.82 × 10⁻⁷. For nonzero edits, the worst row-wise total variation from the intended full-vocabulary distribution fell from 0.03741 to 0.00221. [BF16 census](../results/direction2/viability/representation/census.csv) · [Dose fidelity](../results/direction2/viability/dose_fidelity.png)

| Baseline-supported anchor | Eligible / candidate observations | Original gauge passed | Centered gauge passed |
| --- | ---: | ---: | ---: |
| Fixed quote | 4 / 24 | 0 / 4 | 4 / 4 |
| Shared identifier | 21 / 24 | 0 / 21 | 21 / 21 |

The fixed-row identifier rule selected `the` in 18 of its 21 eligible observations, `return` in two, and `comprehension` in one. This cross-prompt result covers representable word fragments. Evidence for code-specific behavior requires a downstream native response.

The embedding projection used the checkpoint's actual 262144 × 2816 BF16 input table, verified byte-for-byte against its saved native restored-weight hash. The following relative errors use the magnitude of the ideal two-row SC embedding displacement as denominator. They compare each stored edit with the ideal probability target for the same dose. CPU accumulation used float32 and the model's BF16 probability operands. This measures the input to self-conditioning before any denoising response. [Native embedding projection](../results/direction2/viability/representation/projection.json)

| MBPP277 step-2 anchor | Direction | Original relative error | Centered relative error |
| --- | --- | ---: | ---: |
| Triple quote, rows 42/43 | Right | 37.34% | 0.612% |
| Triple quote, rows 42/43 | Left | 15.76% | 0.155% |
| Return, rows 45/46 | Right | 20.18% | 0.00195% |
| Return, rows 45/46 | Left | 14.90% | 0.139% |

A second CPU experiment ran the checkpoint's stock JAX `encode_logits` method, including its BF16 output rounding and scale. For the quote edit, the right/left errors were 37.47% / 15.91% in the original representation and 1.30% / 0.48% after centering. For return they were 20.23% / 15.02% and 0.0044% / 0.70%, respectively. For each anchor the centered zero-dose reconstruction matched all 5,632 original embedding elements. The reference contraction reproduced the stock method bit-for-bit on every stored input. These are isolated CPU-layer measurements on one prompt. [Stock embedder measurements](../results/direction2/viability/representation/stock_cpu_embedder.json)

## Native collection

Both fresh A6000 primary processes completed a full native generation and passed the GSM and matched MBPP gates. Within each process, two step-2 prefills matched in full state, cache and trace. The unchanged continuation matched the native sampler on all four members and all recorded steps. Both focus baselines stopped at step 6 and both batches ran to step 48. [Recorded A6000 baselines](../results/direction2/viability/primary_cross_process_baselines.json)

### Original BF16 representation

All four candidates had an active focus and sufficient baseline support. The numerical grid found **0/4** pairs that met all stored-dose tolerances. The table shows each arm on its own baseline. The last column is the largest absolute departure among the four stored changes from nominal for the grid's selected pair. It is a calibration result. No primary directional branch reached model inference.

| Process | Anchor and rows | Left probability | Right probability | Nominal mass | Max departure |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Triple quote at 42/43 | 0.05093 | 0.01932 | 0.01545 | 0.00536 |
| 1 | `equal` at 36/37 | 0.17084 | 0.22798 | 0.10000 | 0.06115 |
| 2 | Triple quote at 42/43 | 0.31738 | 0.60739 | 0.10000 | 0.04826 |
| 2 | `return` at 45/46 | 0.30278 | 0.29916 | 0.10000 | 0.04953 |

Neither arm qualified for the two prespecified independent prompts, MBPP248 and MBPP445. The primary study ended with four eligibility skips, zero directional comparisons and both conditional prompts untested. [Frozen primary and confirmation decisions](../results/direction2/viability/native/collection_status.json)

### Centered quote confirmation

The independent third process also passed the original native generation, GSM parity, two fresh MBPP prefills, full-batch native continuation and a third breakpoint check. At step 2 the quote probabilities at 42 and 43 were 0.02896 and 0.05343. The original canvas tokens there were 131309 and 212332. Re-encoding both rows at zero dose produced total-variation changes of 1.98 × 10⁻⁸ and 1.53 × 10⁻⁸. Both physical sham runs matched the baseline in terminal full state, complete recorded events and decoded canvas. All three stopped at step 6, and every watched unedited probability matched on steps 3–6.

The two transfer directions below came from separate five-branch probes on the same restored breakpoint. Each passed baseline/no-op equality, forward/repeat-forward equality, edit isolation, native baseline parity and full restoration. Each observed four follow-up steps before the native stop. A fresh analysis of the raw exports reproduced the entire saved paired result. The score margin is the advantage in fitted RMSE for the intended shift on eight untouched positions. Positive values favor the intended direction. [Independent centered pair](../results/direction2/viability/native/centered_pair.json)

| Direction | Requested mass | Source loss | Destination gain | Loss error | Gain error | Spatial margin | Baseline / edited stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Right | 0.0231643 | 0.0231180 | 0.0235687 | −0.0000463 | +0.0004045 | −0.0001467 | 6 / 6 |
| Left | 0.0231643 | 0.0232004 | 0.0230382 | +0.0000361 | −0.0001261 | +0.0001581 | 6 / 6 |

At step 3, rightward transfer increased quote probability at unedited position 41 from 0.11386 to 0.20808. Leftward transfer decreased it at unedited position 44 from 0.90424 to 0.68576. Both local quote centroids moved left relative to their own baseline, by 0.246 and 0.538 positions respectively. Both pooled neighborhood fits also favored left, narrowly. **0/3** tracked neighbor tokens favored the intended shift in both directions. The shared response had RMS 0.03814. The component that changed sign between edits had RMS 0.01952 and cosine 0.00181 with the ideal translation gradient. [Matched directional fits](../results/direction2/viability/native/pairs.png)

The unedited-window probability response faded. Across four watched tokens at twelve untouched rows, RMS differences on step 3 were 0.02126 right and 0.06195 left. By step 4 they were 0.0000040 and 0.0000791. At the native stop the largest absolute difference among those measurements was below 5.4 × 10⁻⁸ in either direction. The quote centroid returned to position 44. These measurements exclude the two directly rescaled rows. [Matched follow-ups](../results/direction2/viability/native/centered_followups.csv)

On the whole 256-token focus canvas, the right and left edits changed 31 and 45 denoiser samples at step 3, and changed acceptance at two and three positions respectively. Inside the twelve-row unedited window, neither edit changed a sampled token at step 3. The left edit changed acceptance and the emitted canvas token at position 36. At step 4 only one sample differed in each direction, while 22 and 38 acceptance decisions differed. By step 5 both edited branches matched their baseline samples, acceptance and canvas at every position. All ten branches stopped adaptively at step 6. Both edited final canvases and decoded texts were identical to baseline.

Job 14234452 produced one validated bidirectional centered comparison, four primary eligibility skips, and zero new-prompt interventions. All collected native positional probes used MBPP277. The conditional and identifier designs are documented in the [construct study](DIRECTION2_CONSTRUCTS.md).

[Matched-dose design and analysis](DIRECTION2_VIABILITY.md)
