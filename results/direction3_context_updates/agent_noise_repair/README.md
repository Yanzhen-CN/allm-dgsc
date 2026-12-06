# Late agent-plan repair with local noise and one SC reset

One simulated delivery prompt, batch4/seed300000/focus3. Nine completed
branch records in the SAME recovery Python worker: eight factorial cells and
one exact joint repeat. These are not nine independent tasks.
[Exact original/updated prompts](../../../docs/DIRECTION3_PROMPT_EXAMPLES.md)
are exported from actual context metadata, including rendered forms.

## Application and observed result

P7 must reach G from S. Initially optimal S->A->G costs2. The prompt update
changes ONLY A->G's open flag from true to false; alternative S->B->G, cost4,
was already in the original prompt. The source has a complete valid A plan
at step3 and remains active; both A references are accepted tokens.

| Late closed-road condition at3 | Final route | Delivery | Native stop |
| --- | --- | --- | --- |
| Keep canvas and SC | A | Blocked | 4 |
| Keep canvas; clear SC once | A | Blocked | 4 |
| Re-noise two sites; retain SC | A | Blocked | 6 |
| Re-noise two sites; clear SC once | B | Valid, cost4 | 5 |

The joint branch generates a complete valid B plan at4 and stops5. Both
route and first move change; package P7 and destination G are preserved.
Open-road controls ALL recover optimal A: the intervention does not force B
regardless of environment. Native time, RNG, done flags and adaptive stopping
remain unchanged; no new generation episode is started.

![Same-worker factorial](figures/agent_joint_effect.png)

Same-worker no-noise cells exclude process recovery as the comparison axis.
All eight cells share one source-canvas fingerprint. The joint repeat matches
full state/trace hash
`4965615b46ca572a35b4a240635ffe55149635d0cf6ceed847942614221ab990`.
[Measurements](noise_factorial.csv) and [repeat check](repeat_check.json).

## Actual edit

No correct B token is supplied. At positions23/40, old A (token236776)
receives its original random step1 input: token152913 (` admittance`) and
22277 (` Он`). The source full state/trace must match
`e8a2248272cd8588520f72d6c85f195cf3344104feb95dadaed7094694baeb03`.
Live A values, acceptance and initial noise IDs are verified before editing;
a mismatch skips the experiment.

SC reset zeroes ALL focal SC embeddings once, not just those two rows.
Normal SC resumes afterward. This does not show that two local SC rows alone
are sufficient. The success needs an external canvas/SC intervention as well
as updated context; plain prompt replacement failed in this late setup.

## Execution and evidence

The first worker completed17 records. An unsupported idle plan then reached
its old validator and an uncaught exception ended Python. The GPU allocation
remained held. Recovery reloaded weights once, verified all17 artifact sets,
and regenerated the EXACT source state/trace and prefix caches. All nine
cells here ran in the recovery process. Ordinary idle-command errors now
return to the same loaded model instead of exiting.

Baselines, step/semantic CSVs, raw-canvas NPZs, final text and tool traces,
lossless gzip token CSVs, journal hashes and matching execution sources are
archived. CPU14271983 passed32 tiny-model/oracle checks; full-checkpoint
native/replay gates passed again after recovery.

Actions execute on copied world state after generation, not irreversibly
during it. This is one controlled application example, not a live-agent
benchmark, broad reliability estimate, or measured latency advantage.
