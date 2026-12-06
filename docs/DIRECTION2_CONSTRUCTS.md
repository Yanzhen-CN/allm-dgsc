# Direction 2 construct experiments

The design asks whether an edit to one variable binding reaches two untouched uses, and whether moving an entire conditional survives native denoising better than moving its keyword. It specifies four hand-authored Python prompts in one batch, seed 100008 and two fresh processes on the same assigned hardware. The first native canvas has 256 tokens. Each branch allows up to eight further native steps with adaptive stopping. H100 job 14257752 completed the prepared panel on December 5 after the earlier request expired in the queue. [Primary design](../configs/direction2_constructs.json) · [Additional controlled and native conditions](../configs/direction2_constructs_secondary.json) · [Completed H100 results](DIRECTION2_CONSTRUCTS_RESULTS.md)

The binding test follows a previous observation on MBPP277. One of 18 directional branches changed five final identifiers consistently, while the matched single-token quote experiment left the final text unchanged in both directions. New prompts and unedited uses give the binding hypothesis a test independent of that original program. [Prior native results and recommendation](DIRECTION2_VIABILITY_RESULTS.md)

## Conditional movement

The two fixed examples clip a value at a lower or upper bound. At completed step 2, each branch receives the same fenced function on its canvas. The source span includes the indentation, predicate, entire indented assignment and terminating newline. An unused `spare = 0` assignment immediately after the conditional reserves six native token slots. The combined edit copies the complete span six slots right from a saved donor and writes the indented assignment `dummy = 0` and its newline into the vacated prefix. The original return and remaining canvas stay at their original positions. Every arm retains its original SC, RNG, cache and native stopping state. The model then runs without further edits. [Token operations](../scripts/direction2_constructs_ops.py)

The seven arms are the prepared scaffold, its physical self-copy, destination-only block copy, source-prefix declaration only, keyword plus declaration, complete block plus declaration, and an exact repeat of the complete edit. Destination-only and declaration-only intentionally expose what either write does on its own. The primary score requires the entire block and declaration at the intended token positions after the next native step on both fixtures in both processes, above the prepared scaffold and keyword control. Later readouts include each token’s probability, emitted-token agreement, denoiser samples, acceptance, changes outside the edited span, and an AST check for the declaration immediately before the equivalent conditional. Native-stop and eight-step endpoints are recorded separately. [Collection](../scripts/direction2_constructs_collect.py)

The upper and lower clipping fixtures share most of their code. The two comprehension fixtures also share a construction. A second resident process tests reproducibility on the same prompts and seed. The unit of task diversity remains the prompt, and these four related prompts support a limited viability assessment.

A separately registered test screens the two unchanged conditional prompts for a complete conditional already visible in an active native canvas. It requires an exact byte-to-token alignment and agreement with the terminal conditional AST. In a qualifying case, the following code through the closing fence is shifted once to reserve six slots. All arms receive that same suffix preparation. The screen locks the first eligible case and step before comparing any intervention branches. [Supplementary design](../configs/direction2_constructs_secondary.json)

An archival screen located a complete ten-token conditional on MBPP464 in two earlier A6000 processes. A second registration tests this naturally generated block after the primary panel. The first eligible active step from 9 through 32 must contain the fully accepted block, and both prepared functions must match the original AST after removal of their single inert assignment. The protocol saves the six raw tail tokens displaced when reserving room. Both workers use the original validated MBPP batch and resident weights. The registration records the time needed to admit this extra test and preserves the primary panel. [MBPP464 rule](../configs/direction2_constructs_late.json)

## Binding movement

The unchanged batch is screened at completed steps 2, 3 and 4. The native AST must contain a single binding, two distinct single-token uses, and two unrelated mirror positions at exactly the same distances. Both identifiers must have at least 0.01 baseline mass at the binder and at least one use under the archived top-16 screening rule. At most two cases qualify. The next fresh process can remap those same bindings on its own native output under the frozen identity requirements. [Screen](../scripts/direction2_role_feasibility.py)

Only one binding’s SC input changes between directions. Its original and alternative token families each include the tokenizer’s bare and leading-space spelling where available. The nominal transfer is the smaller of 0.10 and 80% of the smaller family probability. Both actual donor losses and receiver gains must match the tolerances after native BF16 storage. Every eligible test includes unchanged, physical zero-dose, toward-alternative, toward-original and repeated-toward-alternative branches. The primary contrast is the average change in alternative-minus-original probability at the two unedited uses minus the average at their matched mirrors. The predicted signs must recur on both prompts in both processes. [Dose policy and thresholds](../configs/direction2_constructs.json)

The complementary binding assay installs the same short comprehension and the same binding prior in every arm. Both name families receive 0.25 probability, and the remaining native tokens share 0.50. The sites were fixed from the tokenized source before new generation. Both uses and both mirror rows are identical between arms before the model runs. This assay measures transfer from an intentionally ambiguous binding. Its denominator is reported separately from the naturally supported screen. [Controlled binding fixtures and positions](../configs/direction2_constructs_secondary.json)

## Native collection and controls

Each worker validates the assigned device identities, available memory, BF16 tensor bytes, checkpoint and tokenizer identities, environment and dependency versions. It loads once, runs one native generation on the original MBPP batch, and runs the native checkpoint gate. Both the original and custom batches must pass two fresh-prefill checks, native instrumentation parity and whole-batch native continuation parity. A third fresh custom breakpoint must match its full saved state, cache and trace identity. A physical copy and repeated treatment must agree within the preregistered criteria. Unit and branch outputs are durable. A new worker reconstructs native state from the prompt batch and seed. After Slurm records a terminal state, a detached CPU process checks those artifacts and publishes the denominators in the results document. [Worker and gates](../scripts/direction2_constructs_worker.py)

The primary comparison uses the first native prediction following the write. Count a success when the entire block and declaration are present at their requested positions in the complete-edit arm and absent as a joint event in both the scaffold and keyword-plus-declaration controls. The two prepared prompts and two fresh processes give four planned comparisons.

## Replaying the completed H100 experiment on CPU

From the repository root on Insomnia, the following command verifies collection hashes, native parity, raw branch checksums, repeated controls and restoration. It uses the checkpoint tokenizer and the two saved workers to reproduce the study summary, first-step token table and registered follow-up decision byte for byte. [Raw branch verifier](../scripts/direction2_constructs_report.py) · [First-step and trigger analysis](../scripts/direction2_constructs_readout.py)

```bash
study=/insomnia001/depts/edu/users/wt2358/projects/allm-dgsc/outputs/direction2-constructs-h100-20261204-135133-on-allocation
replay=$(mktemp -d)
PYTHONPATH=.:tests:dg JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python \
  -m scripts.direction2_constructs_readout --study "$study" --run "$study/job-14257752" --out "$replay/analysis"
cmp "$replay/analysis/summary.json" results/direction2/constructs/h100-14257752/summary.json
cmp "$replay/analysis/first-step-positions.csv" results/direction2/constructs/h100-14257752/first-step-positions.csv
cmp "$replay/analysis/next-test.json" results/direction2/constructs/h100-14257752/next-test.json
```

The eight collection files in the saved run summary match commit `be6b5045638e557d4d537c80cc5e7a8b5d803b80` byte for byte. The merged branch also handles host-resident breakpoint logits. The evidence index gives each compact artifact’s checksum and original output path. [Source hashes and worker checks](../results/direction2/constructs/h100-14257752/summary.json) · [Evidence index](../results/direction2/SOURCES.tsv) · [Earlier allocation and retrospective screen](DIRECTION2_CONSTRUCTS_OVERNIGHT.md)
