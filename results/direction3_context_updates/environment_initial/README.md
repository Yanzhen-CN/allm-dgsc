# Registered math cycles and first delivery-agent attempt

All eight initial configurations completed in job14262421 on H100 PCIe80GB,
using one checkpoint load and the original native adaptive stop. Two focal
prompts, one fixed batch/seed each; branches are not independent samples.
Every branch passes artifact/continuation validation; task correctness is
reported separately, including the failed agent update. [Branch table](branches.csv).

## Repeated context changes

GSM480's blue-paint fact alternates4->8->4->8 after steps5,12,19. The required
totals are11->13->11->13. No complete old answer is observed before step5;
the measured ongoing answer sequence is13->11->13, not an observed four-answer
sequence. Yellow subtotal remains9 in the final arithmetic.

| Boundary policy | Stable13 after first update | Stable11 after second | Stable13 after third | Focal native stop |
| --- | --- | --- | --- | --- |
| Retain SC throughout | 9 | 17 | 28 | 37 |
| Reset SC once at each subsequent switch | 9 | 18 | 25 | 33 |

All switches were actually delivered. These primary events use fixed times,
not answer-dependent triggers. Two auxiliary correctness-gated branches happen
to switch at the same times and reproduce their respective full state/trace.
The hold-new control remains13 and stops23. Rebinding the identical new context
twice after12/19 exactly matches hold-new state/trace
`80a462d732fe5a66cdefde170e219411bb465a35c013e8476cc44142d129c818`.

![Math cycles](figures/math_cycles.png)

The arithmetic result at physical position101 repeatedly reopens and is accepted
with the current fact's value. Transient answer1 and unparseable steps are kept.
Stability is evaluated only until the next event or native stop; mean entropy
covers all256 raw positions. These timings are observations on one prompt/seed,
not clean throughput or general adaptation-speed measurements.

## Application illustration: the original attempt fails

A simulated delivery agent carries P7 from S to G. Initially S->A->G costs2;
the alternative S->B->G costs4. The update closes A->G without changing the
package or goal. Both original and fresh updated baselines pass native-output
and restored-state/trace gates and their executable delivery oracle.

From the same step2 snapshot, unchanged state retains A and passes. Closing the
road while retaining SC still ends with A and fails on the blocked A->G move.
It stops natively at5, versus4 for the original control. Package and destination
remain correct. This is a genuine failed update, not a failed model-loading gate.

![Initial agent attempt](figures/agent_rerouting.png)

The route figure shows declarations, including a transient other route; action
execution is checked separately in each branch's full `semantic_score.details`.
Tools execute on state copies after generation, not irreversibly during it.
A prospective same-snapshot SC-reset diagnostic was registered after this result;
it is separate evidence and does not replace this failure.

## Evidence and scope

`baselines/` preserves the four native/fresh baseline traces. Branches preserve
final text, step/semantic CSVs, full-canvas NPZs and lossless gzip token CSVs.
`selected_journal.json` and source mappings retain original artifact hashes.
Gates, hardware, checkpoint-manifest identity, runtime source hashes and initial
plan live in `provenance/` and `attempts/`. Exact matching committed execution
sources are listed in `execution_sources.json`; input batches and the initial
registered plan are frozen alongside them. No full-vocabulary step-logit archive
or general success rate is claimed. The model and allocation remained resident
for follow-up; this archive is the frozen initial eight configurations only.
