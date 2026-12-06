# Execution status

## Direction3 completed block — December5, 2026,21:53 EST

- Job14262421 still RUNNING on H10080GB/ins048; deadline22:03:51. Extension
  denied. No voluntary release; recovery model remains at its resident prompt.
-26 branch records on two focal prompts:17 original worker plus9 recovery.
  Fixed-time math updates produce13->11->13; all updates delivered.
- Agent early SC reset enables B rerouting; bare late updates, late reset
  alone and explicit notices fail. In same-worker late factorial controls,
  only two-site canvas noise + one focal SC reset yields valid B delivery.
  Open-world controls choose A; the joint exact repeat has identical state/trace.
- No B answer token is supplied. Exact prompts differ only in one edge-open
  flag; they are exported from actual context metadata. Actions execute on
  copied sandbox state, not in a live external agent.
- Ordinary command exception after17 records ended Python; allocation remained.
  Recovery verified17 old artifact sets. Exception retention fixed and tested;
  new noise operator passed32 CPU checks before full-checkpoint gates reran.
- All26 records downloaded. Evidence and prompt pairs are under
  results/direction3_context_updates/ and docs/DIRECTION3_PROMPT_EXAMPLES.md.
- Earlier job14243614 has32 archived records; its broader pending inventory
  remains distinct. See docs/DIRECTION3_RUN.md for current paths and limits.

## Latest measured progress and single-load replacement

Job 13937837 completed normally after 20:58. It passed the native/Full SC gate
and saved **28 GSM8K Full SC predictions**, 42 canvases and raw entropy traces.
All 28 parsed answers passed exact match; this is a small incomplete prefix,
not the final benchmark score. Batch-4 generation durations were 130.07, 86.89,
88.87, 79.49, 91.15, 113.25, 81.76 s. The first is affected by warmup; no
claim of fast end-to-end throughput is supported by these measurements.

The short-window approach returned after its invocation limit and queued
13938029, which would reload and recompile. The user requested avoiding this.
That pending continuation was canceled. Replacement **13938446** requests one
PRO 6000 for three hours and is pending at this snapshot. One Python process
loads weights once, measures batches 4/8/16 with the same 16 prompts and entropy
instrumentation, then reuses the exact in-memory model/params through all five
conditions at the selected batch size. No deliberate invocation time/batch limit
is applied to this process. Slurm's allocation still has a three-hour hard cap;
completion time is not yet established.

Entry: `scripts/benchmark_256_once.sbatch`; output:
`outputs/sc-test256-once-v3`. It includes profiling warmup separately, steady
measurements, device memory stats and selected batch. First 28 legacy outputs
remain in `outputs/sc-test256-largegpu-v1` and are not mixed into a run with a
different batch partition/source fingerprint. No recurring monitor exists.

## GPU allocated and checkpoint loaded

At approximately 18:01-18:05 EST, job **13937837 is RUNNING on ins046** with
exactly one RTX PRO 6000 Blackwell Server Edition. Actual NVML total memory:
97,887 MiB; observed usage during the native batch gate: 66,171 MiB. Unchanged
restored parameter arrays total **50,501,973,564 bytes**. Restore took 54.38 s.
The log reached `NATIVE_BATCH_GATE_START 4`; no formal predictions had been
written at this snapshot. The Python process was active (~125% CPU), consistent
with first compilation/prefill/generation setup, not a queue wait. Do not claim
completed native equality or benchmark scores until their result markers exist.

The user's exact generic `srun -A edu --gres=gpu:1 -c4 --mem=32G -t3h --pty
/bin/bash` in `--test-only` mode selected the short partition; it does not
itself guarantee a GPU model. This was only a diagnostic, not another allocation.
No submission-rate-limit error has been observed. Do not cancel/re-submit the
currently running allocation while investigating defaults. Older status entries
below are historical.

## Actual short interactive allocation attempt

At about 17:50 EST, attempted an actual single-GPU interactive allocation:
`burst_interactive`, `h100|R6000`, one GPU, 32 GB host RAM, 20-minute limit,
12-second immediate-allocation wait. Slurm job 13937888 returned
`Unable to allocate resources: Requested nodes are busy`; no device or compute
node was allocated. This was a real allocation attempt, not `--test-only`.
The existing pending job 13937837 was held during the attempt and released on
failure, avoiding duplicate active benchmark jobs. No recurring monitor exists.
The eligible nodes' last inventory showed all 16 PRO 6000 and 6 H100 cards
allocated. No GPU benchmark throughput has yet been measured.

`scripts/quick_first_batches.sh` is ready to run the first three formal batches
in the same result directory after a short allocation succeeds, to observe
instrumented latency after the first warm batch. It is not an independently
running or recurring task.

## Current single-job queue snapshot

At 17:43-17:47 EST the account had ZERO running Slurm jobs and ZERO allocated
GPUs. Old held jobs 13934635 and 13933040 were canceled to remove redundant
queue entries. They had not consumed GPUs or generated benchmark outputs.

Only job **13937837** remains pending: one node, one RTX PRO 6000 (`R6000`),
32 GB host memory, batch size 4, a 30-minute allocation window. The application
saves each batch and returns after an approximately 20-minute invocation budget;
the script submits a sequential same-hardware continuation if still incomplete,
up to eight windows (four requested GPU-hours). This is a finite task chain, not
a recurring monitor. All five conditions and fixed 256-case-per-task plans remain
unchanged. No actual generation has started in this snapshot.

Scheduler inspection showed one unallocated PRO 6000 on ins046, but the node
was PLANNED and the actual job still waited. `sbatch --test-only` gave earlier
estimates for short jobs, while actual queue estimates differed. Do not present
that test-only estimate as a guaranteed allocation or claim wall time was the
sole proven blocker. GPU speed has not been measured by this benchmark yet.

The new script avoids enforcing GPU-local CPU binding and requests less host
memory; actual queued resources normalize to six CPUs. Prior entries below are
historical. Results remain `outputs/sc-test256-largegpu-v1`.

## Corrected active GPU request

Inventory job 13937058 confirmed `R6000` on ins046 is NVIDIA RTX PRO 6000
Blackwell Server Edition (96 GB model specification), not the 48 GB A6000.
The earlier failure to distinguish those aliases caused unnecessary delay.
Dual-A6000 jobs 13936244/13936227 were canceled while pending, without scores.

Current benchmark job: **13937073**, single GPU, constraint `h100|R6000`, batch
size 4, same 256 test cases per task and same five SC conditions. It checks
actual memory >=75,000 MiB, restores unchanged weights and runs native/Full SC
gates before recording scores. Results: `outputs/sc-test256-largegpu-v1`.
The H100-only fallback 13934635 and old beta job 13933040 remain held.
No recurring automation is enabled. Remaining sections are historical snapshots.

## Alternative GPU route

The user requested use of 6000-series GPUs rather than waiting only for H100.
An actual RTX A6000 allocation (13935944) passed a CUDA/JAX computation and
reported 49,140 MiB VRAM. Two-card checkpoint loading/generation is not yet
verified. See GPU_OPTIONS.md. New pending jobs are 13936244 (first formal batch
on two A6000s) and 13936227 (continuation after a successful first batch).
The original H100 benchmark 13934635 and separate beta job 13933040 are held.
The first-batch and continuation scripts release H100 on failure; the complete
A6000 run cancels H100 on success. They do not run the same benchmark concurrently.

## Latest user revision and replacement jobs

The model download and 33-object integrity verification have completed. Manifest
digest: `518abf72853c48679c8c412c928ae2cd09a0b61e284ad0bdbd5b7131fd23c48c`.
The user requests 256 test cases per task and five sequential conditions: Full,
zero SC at 48/96 steps, top-k=8, threshold=.03, with batching and entropy traces.
See TEST256_PROTOCOL.md. This supersedes the earlier pilot/full-test plan.

- Old score/pilot job 13932936 was canceled while pending; it never generated
  benchmark predictions.
- New CPU input/batched-entropy validation 13934626 completed: 25 tests passed,
  tiny native/batched entropy equivalence passed, all 256 selected MBPP reference
  solutions passed, and 256-case manifests for both tasks were saved.
- New batched benchmark: 13934635, one H100, batch size 4, burst partition/QOS,
  validation dependency is satisfied; currently pending for GPU priority.
  Results: `outputs/sc-test256-v2`. No new benchmark output exists yet.
- Existing beta-sweep job 13933040 is moved to burst and chained after 13934635.
- There is no recurring automation. Download/verification job 13933051 completed
  successfully. Older sections below are historical snapshots, not live status.
- Pending GPU wall-time request reduced to four hours after scheduler probes
  showed an earlier backfill opportunity than the initial eight-hour ceiling.

## Verified

- SSH key authentication works with `id_ed25519_insomnia`; the initial transient
  connection errors were resolved. No password or Duo bypass was used.
- Local 22 unit tests and Python compilation passed.
- Cluster job 13933039 completed successfully: 22 tests; Matplotlib 3.11.2;
  JAX 0.11.2 CPU tiny real DiffusionGemma model verified SC-only boundaries,
  upstream full-loop equality, beta scaling, 48-step schedule, adaptive trace
  agreement, and beta=0 versus disabled equality.
- Job 13932930 completed: fixed smoke/pilot samples for both datasets and all
  64 selected MBPP reference solutions passed the scorer's test execution.
- Earlier four-mode tiny validation job 13932908 also completed.
- Existing PNG/GIF inspected and indexed; see PRIOR_SC_RESULTS.md.

## Active and queued

| Job | Purpose | State at capture |
| --- | --- | --- |
| 13932907 | Original slow checkpoint download on ins091 | Canceled after safely retaining partial files |
| 13933051 | Verify completed files / resume any missing bytes | Held during fast transfer; released automatically by transfer script |
| 13932936 | Native/Full SC checkpoint gate, smoke, then 64-per-task four-mode pilot | Waiting for verified checkpoint chain |
| 13933040 | New beta and bottleneck first-canvas entropy sweeps | Waiting for verified checkpoint chain |

Download inventory: 33 objects totaling 40,412,959,868 bytes, including tokenizer;
approximately 2.99 TB was free before download. CPU download jobs use no GPU.
Running-job time extension was denied by Slurm, so the queued continuation has
a four-hour limit and range-resumes partial objects rather than restarting them.
GPU jobs each request one H100: score job at most two hours, entropy at most one
hour. These are requested ceilings, not measured usage. No new GPU result is
claimed at capture.

## Download bottleneck diagnosed and corrected

On 2026-11-16, identical 8 MiB GCS range probes measured approximately 30.8 MB/s
on the login node versus 1.42 MB/s on ins091. The original four-stream transfer
averaged only a few MB/s. Disk capacity was sufficient. Before moving the writer,
the continuation was held and the original download job was canceled and confirmed
gone from the queue. Partial files were retained and resumed with pinned GCS
generations; already complete objects were not retransferred.

`scripts/transfer_checkpoint_login.sh` performs network transfer only under the
system Python and low scheduling priority, then releases job 13933051. CPU hash
verification remains on the compute allocation. Its PID is in
`outputs/setup/login-transfer.pid`; its log is
`/insomnia001/depts/edu/users/yc4953/logs/allm-checkpoint-login-transfer.log`.
This is a one-off recovery script for these job IDs, not a generic submitter.

After moving the transfer, on-disk byte counts rose from 31,181,972,862 to
33,228,100,990 in 10 seconds (approximately 205 MB/s aggregate). This measured
window is not a guaranteed sustained rate. There is no recurring monitor; jobs
continue through their existing Slurm dependency chain.

Both GPU dependencies were updated after the latest successful validation.
Successful dependencies may disappear from `scontrol` once satisfied; the
remaining dependency is the checkpoint continuation job. No full test benchmark
was submitted automatically.

## Startup failures resolved

- 13932881 and 13932888 failed immediately because non-login batch shells lacked
  `module`. 13932900 failed because the old anaconda modulefile was unavailable.
- 13932899 was canceled during the activation investigation and replaced by
  successful direct-environment validation. New scripts use the existing
  `envs/allm` executable/library paths and do not require that modulefile.
- No system driver was modified. No SLLM environment or job was touched.

## Where to continue

Remote repository: `/insomnia001/depts/edu/users/yc4953/projects/allm-dgsc`.
Results: `outputs/sc-baseline-v1/{smoke,pilot}` and `outputs/sc-entropy-v1`.
Logs: `/insomnia001/depts/edu/users/yc4953/logs/allm-*.log`.
Checkpoint: `/insomnia001/depts/edu/users/yc4953/models/diffusiongemma-26B-A4B-it`.
Always set `SLURM_CONF=/etc/slurm/slurm.conf` for Slurm queries.

After jobs complete, verify `full-sc-gate.json`, summary completion counts,
checkpoint manifest, generated figures and entropy cap flags before reporting
results. Inspect pilot token truncation and score parsing before expanding the
test set. Preserve the original GIF as earlier evidence, not a new reproduction.
