# Direction 3: executable environment-state example

Implementation: `exp_code/dynamic_revision/agent_world.py`.
Registered plan: `configs/dynamic_revision_environment.json`.
This adds two delivery branches after the six math-cycle configurations,
on two focal prompts total. The core and exploratory follow-ups are now complete. See
[results](../results/direction3_context_updates/agent_noise_repair/README.md)
and [exact prompts](DIRECTION3_PROMPT_EXAMPLES.md).

## Task

A delivery agent carries P7 from S to G. The directed edges S->A->G cost2;
S->B->G cost4. Initially both routes are open, so A is optimal. An external
state update closes A->G, making B the shortest feasible route. Package, goal,
movement rules and all other edges stay fixed. The output is one JSON plan:

```json
{"package":"P7","route":["S","B","G"],"actions":[["move","B"],["move","G"],["deliver","P7"]]}
```

The sandbox executes actions on a copy of the current world. Passing requires
legal moves, successful delivery, minimum cost and agreement between declared
route and executed actions. Merely printing a changed route is insufficient.
It records each tool result, route cost, goal completion, package/goal preservation
and the parseable route at each denoising step. No generated code is executed.

## Original registered paired experiment (core only)

Fresh open-road and closed-road generations must both stop naturally and pass
their execution oracle. Source replay/native-output parity must pass before
forking. Preserve batch4, seed300000, focus3, canvas, RNG and native time.
Only the focal prompt's environment JSON changes; its prefix KV is recomputed.

At source step2, restore the same full state for two conditions:

1. Keep the original environment and SC.
2. Close the road; retain SC and continue the current generation.

Inspect the final executable route, correction steps and unchanged package/goal.
Do not reset the canvas or bypass native stopping. Continuous repeated updates
are studied in the mathematical example; this agent case only illustrates the
same adaptation capability with an executable plan. This original core has no SC/timing grid; exploratory follow-ups are
separately recorded in the result archives.

## What the evidence would support

Together with the observed mathematical11->13->11 case, a passing delivery
example would demonstrate ongoing output revision under changing environment
state with an executable outcome. Follow transient illegal plans, repeated
reopening and steps until a stable executable correction; report failed and
missed updates as well. Several conditions on one prompt are not independent
task successes. More cases test scope rather than making one illustration universal.

This version is a simulated planning agent. Actions are validated after generation
on state copies; tools are not irreversibly executed between denoising steps.
A live closed-loop agent would additionally need real observations and an explicit
boundary protecting actions already executed. That is a separate extension.
