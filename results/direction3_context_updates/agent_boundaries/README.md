# Agent revision depends on timing and SC policy

Exploratory follow-up on the SAME delivery prompt, batch4/seed300000/focus3,
after the [initial road-closure failure](../environment_initial/README.md).
Nine completed branch records here, not nine independent tasks. All native
and fresh-baseline gates pass. [Branch table](branches.csv).

At each boundary retain canvas, RNG, native time and stopping. Replace the
environment prefix KV and optionally clear focal SC once; normal SC resumes.

## Step2: clearing stale feedback enables rerouting

| Environment | Retain SC | Reset SC once |
| --- | --- | --- |
| Road open | A route, valid | A route, valid |
| A->G closed | A route, blocked | B route, valid |

The open/reuse branch is in the initial archive. The closed/reuse diagnostic
exactly repeats the original failed branch's full state/trace hash
`de71d0bafa420419d28eb0b54cc73c6418479a84197b39693fd9198fe2ba2e34`.
The reset branch first has a correct executable B plan at4 and stops5. Both
route and first move change, P7 reaches G at cost4, and other requirements
are preserved. No B token was written into the canvas. Open/reset still
chooses optimal A: resetting does not generically force B in this example.

## Step3: the already valid plan resists revision

The untreated source first has a complete valid plan at3 and stops4. This
boundary was selected from that baseline BEFORE late outcomes. Regenerated
source state/trace exactly matches the initial hash
`e8a2248272cd8588520f72d6c85f195cf3344104feb95dadaed7094694baeb03`.

| Environment | Retain SC | Reset SC once |
| --- | --- | --- |
| Road open | A route, valid | A route, valid |
| A->G closed | A route, blocked | A route, blocked |

Both closed branches stop4. Adding a truthful explicit closure notice,
without supplying B, also retains A under both SC policies and stops4;
its fresh closed-world baseline is valid. Prefix length also changes, so
that comparison does not isolate linguistic salience.

This supports an early, state-dependent benefit of boundary SC reset on
this task, not reliable late or perpetual adaptation. Remaining iterations
and the established visible plan are not separately identified as causes
of late failure. Selective initial-noise trials are separate follow-ups.

## Evidence

`agent_factorial.csv` identifies the eight cells, raw branch paths and source
canvas fingerprints. Source-canvas hashes match within each boundary. Tool
execution traces remain in each branch's semantic_score.details. Tools execute
on copied sandbox state after generation, not in a live external system.
`execution_source/` matches recorded committed bytes before the subsequent
noise-operator update. Original failures and unhelpful notices remain archived.
