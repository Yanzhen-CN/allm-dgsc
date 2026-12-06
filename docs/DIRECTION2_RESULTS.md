# Direction 2 results

The frozen positional pilot completed **five of six conditions** on MBPP277. It transferred probability for a quote or `return` token between two rows of the model’s self-conditioning (SC) input, then resumed native denoising. The step-4 quote condition failed its baseline eligibility rule. The quote edits changed predictions at untouched positions, but neighboring patterns did not follow both edit directions. One half-dose `return` edit renamed two variables across five token positions.

| Study | Completed evidence | Scope |
|---|---|---|
| Original pilot | Five validated conditions and one eligibility skip | One prompt, one seed |
| [Fresh-process controls](DIRECTION2_REPRODUCIBILITY_RESULTS.md) and [first native step](DIRECTION2_FIRST_STEP.md) | Native controls passed within each process. Some baselines diverged across processes. | Repeats of the same batch |
| [Full-dose quote replication](DIRECTION2_PAIRED_QUOTE.md) | 0/3 processes passed the two-direction criterion | One prompt, one seed |
| [Matched-dose study](DIRECTION2_VIABILITY_RESULTS.md) | Four primary dose-matching skips and one validated centered quote pair | One prompt |
| [Whole-conditional and binding study](DIRECTION2_CONSTRUCTS_RESULTS.md) | H100 job 14257752 ran all four prepared conditional comparisons. None retained the six-token shift and its `dummy = 0` filler at the first native step. The reverse-sign follow-up did not trigger. | Two clipping prompts, each repeated in two workers with the same seed |
| [Retrospective H100 screen and expired allocation](DIRECTION2_CONSTRUCTS_OVERNIGHT.md) | 0/3 archived MBPP464 processes offered the target block. Earlier job 14245019 expired before allocation and produced zero intervention observations. | One archived prompt screened for eligibility |
| [Prefix alignment and whole-block self-conditioning](DIRECTION2_BLOCK_SC_RESULTS.md) | Step 2 had 0/4 complete relocations after the canvas edit. At step 3 moving self-conditioning alone or with the canvas preserved the rearrangement through native stopping in both layouts and both workers. | One clipping prompt, one seed, two fresh workers per study |

## Original pilot

Job 14034065 supplied the three eligible half-dose conditions and the step-4 quote skip. Job 14048218 completed both full-dose conditions in fresh H100 workers. Each passed native generation, checkpoint and MBPP parity, no-op, repeated-forward and restoration checks. [Five-condition revalidation](../results/direction2/pilot/revalidation.json) · [Condition identities](../results/direction2/pilot/analysis_manifest.json)

One MBPP277 case, seed 100008, focus 2, original ordered batch `[mbpp:133, mbpp:464, mbpp:277, mbpp:59]`; SC rows 42/43, unchanged checkpoint/BF16/native sampler, 256-token canvas and original 48-step schedule. No grid expansion or mathematical changes.

The original step-4 quote skip has p(42)=5.54751924e-10 and p(43)=3.97895580e-12, both below .01. This is an eligibility skip, not a null intervention. Development thresholds remain quote p(42),p(43)≥.01 and return p(42)≥.2, plus active focus, finite logits and editable rows.

Denominators: **5 validated conditions, 25 branches, 96 observed follow-ups, 7896 saved watched-probability rows** (including pre-edit/imposed observations). Forward/reverse provide 36 paired step/direction comparisons and 2 extra branch observations after baseline stop. If an edited branch stops first, the missing branch steps are also censored. Conditions, branches and steps are not independent examples; the effective example/seed count remains one. Canvas0 traces do not establish full-response, multi-canvas MBPP accuracy.

| Probe | B / noop / F / R / repeat completed stop | Observed follow-ups B / F / R |
|---|---|---|
| t2_quote_half | 6 / 6 / 6 / 7 / 6 | 4 / 4 / 5 |
| t2_return_half | 6 / 6 / 6 / 7 / 6 | 4 / 4 / 5 |
| t4_return_half | 6 / 6 / 6 / 6 / 6 | 2 / 2 / 2 |
| t2_quote_full | 7 / 7 / 6 / 6 / 6 | 5 / 4 / 4 |
| t2_return_full | 7 / 7 / 6 / 6 / 6 | 5 / 4 / 4 |

All validated branches report `focus_stopped=true` and native `adaptive` stop. Stop reason and focus-stopped flags for every branch are in `measurements.json`; native stopping is retained. Five requested follow-ups do not mean five observed. No values are filled in after a stop.

## Actual probability transfer

| Probe / direction | Requested | Actual source loss | Actual destination gain | Pair mass error | Loss minus request | Gain minus request |
|---|---:|---:|---:|---:|---:|---:|
| t2_quote_half / forward | 0.0178386928 | 0.0185012483 | 0.0192825087 | 0.000781260332 | 0.000662555557 | 0.00144381589 |
| t2_quote_half / reverse | 0.0156538696 | 0.0162706119 | 0.00967372858 | -0.00659688335 | 0.000616742304 | -0.00598014104 |
| t2_return_half / forward | 0.46006595 | 0.484541942 | 0.44741721 | -0.0371247316 | 0.0244759917 | -0.01264874 |
| t2_return_half / reverse | 0.000535645963 | 0.00056496325 | 2.73558953e-13 | -0.000564963249 | 2.93172869e-05 | -0.000535645962 |
| t4_return_half / forward | 0.499999223 | 0.523324826 | 0.499998411 | -0.0233264151 | 0.0233256031 | -8.11998604e-07 |
| t4_return_half / reverse | 4.27855803e-08 | 0 | 4.25433443e-08 | 4.25433444e-08 | -4.27855803e-08 | -2.4223602e-10 |
| t2_quote_full / forward | 0.303099313 | 0.303099313 | 0.318024585 | 0.0149252721 | 0 | 0.0149252721 |
| t2_quote_full / reverse | 0.119349403 | 0.119349403 | 0.114513074 | -0.00483632919 | 0 | -0.00483632919 |
| t2_return_full / forward | 0.641661251 | 0.641661251 | 0.650291715 | 0.00863046484 | 0 | 0.00863046484 |
| t2_return_full / reverse | 0.00117006038 | 0.00117006038 | 1.60982339e-14 | -0.00117006038 | 0 | -0.00117006038 |

All doses use full-vocabulary softmax of stored logits, evaluated on the host. BF16 rounding is measured, not corrected to force conservation. Equal fractions do not mean equal absolute forward/reverse doses. Step-4 return reverse changes both SC embeddings by exactly zero after rounding, so its unchanged continuation is not resistance to a substantial intervention. An imposed `after_edit` displacement is not a model response; other tokens at rows 42/43 are directly rescaled and are excluded from unedited-neighbor measurements.

## Model response

| Probe / direction | Final differing token positions | Decoded final canvas equals own baseline |
|---|---|---|
| t2_quote_half / forward | [] | True |
| t2_quote_half / reverse | [] | True |
| t2_return_half / forward | [44, 46, 48, 50, 57] | False |
| t2_return_half / reverse | [] | True |
| t4_return_half / forward | [] | True |
| t4_return_half / reverse | [] | True |
| t2_quote_full / forward | [] | True |
| t2_quote_full / reverse | [] | True |
| t2_return_full / forward | [] | True |
| t2_return_full / reverse | [] | True |

In the validated half-dose probes, the large imposed anchor moves revert toward quote position 39 or return position 42. The t2 return forward branch and its repeat retain variable-name changes at unedited positions 44,46,48,50,57: `return {key: value for key, value in d.items() if value >= n}` becomes `return {k: v for k, v in d.items() if v >= n}`. This is persistent neighboring output variation, not a coherent one-position relocation. Other half-dose final canvases equal their baselines. Some transient noisy tokens and acceptance changes revert; both t2 reverse branches stop one step later. No new functional correctness test is claimed; complete saved focus canvases include a later truncated assertion.

The completed full-dose branches show **reverted anchor relocation with transient unedited-neighbor probability and acceptance effects**. By step 6, quote is concentrated near its own baseline position 42, and return near its own baseline position 45; neither retains the imposed 42→43 relocation. Both directions of both probes end with zero differing canvas IDs. Small unedited probability differences remain (maximum newline deltas about 2.10e-5 for full quote and 1.55e-6 for full return); these do not constitute coherent neighboring-token following. The earlier half-return renaming is the only persistent final-canvas difference among the validated conditions.

A denoising-step reduction is **not measured runtime improvement**. Boundary durations, when saved, include synchronization, tracing, hashing and export, with uncontrolled compilation/order effects; there is no matched latency benchmark. A focus-canvas stop also does not prove a full-batch speedup.

The half-dose and full-dose studies used their own native baselines. The earlier manual sessions gave quote probability 0.57775736 and 0.05986606 at row 42 of step 2, even though rows 42 and 43 had the same canvas token IDs. The original batch run gave 0.03567739 and the interrupted H100 baseline gave 0.30309931. The hardware, execution history and dose do not vary independently in these records. [Baseline comparisons](DIRECTION2_REPRODUCIBILITY_RESULTS.md)

| Validated condition | Per-step probabilities, acceptance and final output | Position profiles |
|---|---|---|
| t2_quote_half | [Measurements](../results/direction2/pilot/t2_quote_half/measurements.json) · [Decoded canvases](../results/direction2/pilot/t2_quote_half/decoded_canvases.json) | [Heatmap](../results/direction2/pilot/t2_quote_half/position_heatmaps.png) · [Centroid](../results/direction2/pilot/t2_quote_half/centroids.png) |
| t2_return_half | [Measurements](../results/direction2/pilot/t2_return_half/measurements.json) · [Decoded canvases](../results/direction2/pilot/t2_return_half/decoded_canvases.json) | [Heatmap](../results/direction2/pilot/t2_return_half/position_heatmaps.png) · [Centroid](../results/direction2/pilot/t2_return_half/centroids.png) |
| t4_return_half | [Measurements](../results/direction2/pilot/t4_return_half/measurements.json) · [Decoded canvases](../results/direction2/pilot/t4_return_half/decoded_canvases.json) | [Heatmap](../results/direction2/pilot/t4_return_half/position_heatmaps.png) · [Centroid](../results/direction2/pilot/t4_return_half/centroids.png) |
| t2_quote_full | [Measurements](../results/direction2/pilot/t2_quote_full/measurements.json) · [Decoded canvases](../results/direction2/pilot/t2_quote_full/decoded_canvases.json) | [Heatmap](../results/direction2/pilot/t2_quote_full/position_heatmaps.png) · [Centroid](../results/direction2/pilot/t2_quote_full/centroids.png) |
| t2_return_full | [Measurements](../results/direction2/pilot/t2_return_full/measurements.json) · [Decoded canvases](../results/direction2/pilot/t2_return_full/decoded_canvases.json) | [Heatmap](../results/direction2/pilot/t2_return_full/position_heatmaps.png) · [Centroid](../results/direction2/pilot/t2_return_full/centroids.png) |

[Replay the pilot analysis](../scripts/direction2_replay_pilot.py).
