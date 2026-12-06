# Direction 3: execution and findings

Updated December5, 2026,21:53 EST. Job14262421 remains RUNNING on one
H100 PCIe80GB/ins048. Started19:03:51; hard deadline22:03:51 EST.
An extension to four hours was denied. The allocation has not been cancelled.
All26 branch records are complete and downloaded; model remains resident.
These reuse two focal prompts/seeds, not26 independent examples.

## Findings

- Fixed-time math updates after5/12/19 produce observed13->11->13. Retained
  SC stabilizes those answers at9/17/28; boundary resets at9/18/25. The initial
  old11 is not yet visible before5. Same-context rebind and gated counterparts
  match their controls exactly. Final arithmetic and unchanged yellow9 checked.
- A simple delivery task changes ONLY A->G's open flag. Early state replacement
  retains an obsolete A plan; one SC reset enables B. Late state replacement,
  late SC reset alone, and an explicit notice all fail after a valid plan exists.
- At that SAME late source, two-site initial noise PLUS one global focal SC
  reset produces B and valid delivery. Each alone fails. Open-road controls
  recover A, and an exact joint repeat matches full state/trace. All eight
  factorial cells run in the same recovery worker, preserving native time,
  RNG and stopping; no correct B token is inserted.

[Evidence index](../results/direction3_context_updates/README.md) and
[exact prompt pairs](DIRECTION3_PROMPT_EXAMPLES.md). Agent actions execute in
sandbox state copies after generation. This is a controlled application
illustration and a limitation of bare updates, not broad reliability or a live
agent benchmark. SC reset clears all focal feedback once; only canvas noise
is localized to positions23/40.

## Record counts and recovery

Initial worker: eight core branches plus nine exploratory controls =17.
An idle plan requested the new noise operator before its loaded validator
supported it. The uncaught command exception ended Python; GPU remained in
its allocation shell. Recovery reloaded weights once and verified all17
completed artifact sets. The console now catches ordinary command errors and
retains its model object. CPU14271983 passed32 mechanism/oracle checks;
the console guard has a separate passing regression test.

Recovery worker: five selective-noise branches (including exact repeat), then
four same-worker no-noise controls =9. Source state/trace, old/new prefix KV,
checkpoint identity and hardware match; native output/replay gates pass again.
The native original agent plan is valid at3, stops4; successful joint repair
is valid at4 and stops5. Failed and delayed continuations remain recorded.

## Live paths

- tmux allm-revision-cycles on2402-login-001; currently at resident Python prompt.
- Job14262421, no duplicate GPU request. Never send terminal Ctrl-C to pause.
- Checkout /insomnia001/depts/edu/users/yc4953/projects/allm-dgsc-revision-suite-20261203.
- Original output outputs/revision-cycles-14262421.
- Recovery output outputs/revision-noise-recovery-14262421.
- Log /insomnia001/depts/edu/users/yc4953/logs/allm-revision-cycles-14262421.log.
- Latest active plan configs/dynamic_revision_agent_verify.json.
- Local raw copies outputs/direction3-cycles-14262421/server/.

The separate earlier job14243614 ended by TIMEOUT after two hours and has32
archived branch records. Its unexecuted broader inventory was not silently
completed; the current block focuses on math cycles and one application case.
No system-driver change or SLLM modification was made.
