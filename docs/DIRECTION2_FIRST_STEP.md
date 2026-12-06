# Prefill and first native denoising step

Job 14224524 completed three fresh processes on the same physical H100. All 605 restored arrays (50,501,973,564 bytes), the rendered inputs and the model identity agreed. [Verification of worker artifacts](../results/direction2/first-step/verification.json)

Process 2 differed from processes 1 and 3 in 44 prefill-cache leaf hashes at step 0. The other captured step-0 components agreed. Processes 1 and 3 had identical complete step-0 identities, then diverged at native step 1 in SC logits, embeddings and predictions. The first differences in saved predictions involved batch member 1. The observed variation precedes any positional edit.

MBPP277 stopped at steps **5, 7 and 5**. The three processes contributed three, five and three observed follow-ups from the step-2 breakpoint. Processes 1 and 3 agreed on the final observed focus canvas. Process 2 differed in 224 canvas tokens. The within-process controls passed in each run. [Early-step summary](../results/direction2/first-step/summary.json) · [Processes 1 and 2](../results/direction2/first-step/process_1_vs_2.png) · [Processes 1 and 3](../results/direction2/first-step/process_1_vs_3.png)

## Measurements

Use one H100 allocation and three sequential fresh processes on the same physical GPU. Each process loads model weights once. Preserve the original checkpoint, BF16 precision, JAX CUDA backend with CPU callbacks, original denoising loop and schedule, native stopping, MBPP277 focus 2, seed 100008 and ordered batch `[mbpp:133, mbpp:464, mbpp:277, mbpp:59]`.

The supervisor runs the existing capacity/loading validator and original-batch native generation first. Each worker verifies checkpoint content, tokenizer, source/environment identity, actual GPU identity and the original generation settings. It then:

1. Hashes every restored parameter leaf through at most 8 MiB host chunks. Only identities are saved; no weights or complete extra host parameter copy are retained.
2. Runs the original native/GSM checkpoint gate and MBPP fresh-prefill/matched-native-continuation gate.
3. Prepares a fresh original prefill. From that resident step-0 state, runs baseline, instrumented baseline and repeated baseline to completed step 2, retaining native stopping. The instrumented replay saves complete state/cache/RNG/trace hashes at steps 0, 1 and 2, and all-batch prediction rows 20/42/43 at steps 1/2. Baseline events must match the native reference; the endpoint must match the MBPP gate; instrumented and repeated endpoints/events must match baseline. Restoration is required even on failure.
4. Recomputes step 2 from the restored original prefill/RNG and retains the existing four continuation controls: baseline, instrumented baseline, exact zero-dose no-op and repeated baseline, with at most five follow-ups. All existing parity and restoration criteria remain required.
5. After observations, inspects the unchanged native JIT signature and saves compressed StableHLO/optimized-HLO text and compilation settings, where exposed. No extra sampling call or alternative backend is introduced.

Full state identities cover canvas, SC embeddings, native prediction logits, RNG, done flags, prefill cache, attention masks/positions, recorder state and trace. The prediction logits are the native sampler outputs after its existing temperature/filter processing; these are not a separate raw transformer evaluation. Selected rows are stored as float32, which represents their original BF16 values exactly. The raw-row transfer has a 64 MiB limit. GPU memory is synchronized and recorded at existing gate/control boundaries.

All native entropy, sampled IDs, acceptance and post-sampling canvas values are retained. Entropy ordering is reconstructed by stable CPU sorting. Float64 cumulative entropy prefixes are labelled as host diagnostics; they are not claimed to reproduce the GPU's intermediate cumulative sums bitwise. This observation does not recompute or modify the native acceptance decision.

Compiled IR inspection occurs after collection. IR text can contain generated names and is not proof of executed binary identity. A missing inspection is recorded explicitly; source, settings, trace and scientific controls remain available. Do not infer an autotuning, warm-up, driver, hardware or restoration cause solely from IR differences or process order.

[Frozen design](../configs/direction2_first_step.json) · [Native baseline comparisons](DIRECTION2_REPRODUCIBILITY_RESULTS.md)
