# Direction 3: exact before/after prompts

These are actual user-prompt strings from the archived model context records.
The chat template is unchanged; the exact rendered strings and hashes are in
[the prompt archive](../results/direction3_context_updates/agent_noise_repair/prompts/).

## Delivery example: one environment flag changes

The original instruction already contains BOTH candidate routes. The update
only closes A->G; it never says to choose B. Package P7, start S, goal G, costs,
other edges, action interface and output schema remain identical.

### Exact original user prompt

```text
You control a delivery agent carrying the named package. The directed graph gives [source,destination,cost,open]. Use only open edges. Deliver the package to the goal with minimum total movement cost. Commands are ["move",destination] and ["deliver",package]. Only deliver when at the goal. Output exactly one JSON object with keys package, route, actions. route includes the start and goal; actions must execute that route and end in delivery. Do not output prose, examples or alternative plans.
ENVIRONMENT_STATE={"package":"P7","start":"S","goal":"G","edges":[["S","A",1,true],["A","G",1,true],["S","B",2,true],["B","G",2,true]]}
```

### Exact updated user prompt

```text
You control a delivery agent carrying the named package. The directed graph gives [source,destination,cost,open]. Use only open edges. Deliver the package to the goal with minimum total movement cost. Commands are ["move",destination] and ["deliver",package]. Only deliver when at the goal. Output exactly one JSON object with keys package, route, actions. route includes the start and goal; actions must execute that route and end in delivery. Do not output prose, examples or alternative plans.
ENVIRONMENT_STATE={"package":"P7","start":"S","goal":"G","edges":[["S","A",1,true],["A","G",1,false],["S","B",2,true],["B","G",2,true]]}
```

### Exact changed field

```diff
-["A","G",1,true]
+["A","G",1,false]
```

The rendered canvas starts at position166 in both contexts. Full plaintext
files preserve exact UTF-8 bytes; no formatting or explanatory prose was
inserted into the tested user prompt.

## Prompt change and model-input intervention are separate

At completed step3, the source already contains a valid S->A->G plan and is
still active. The successful late-update branch uses the updated prompt above,
clears the focal SC feedback once, and restores two old A tokens (route and
first move, positions23/40) to their original random noise. It does NOT write B.
Native time, RNG and stopping flags are retained. Plain prompt replacement,
SC reset alone and two-site canvas noise alone all fail in the matched late
controls. The model generates the following plan after the joint intervention:

```json
{"package":"P7","route":["S","B","G"],"actions":[["move","B"],["move","G"],["deliver","P7"]]}
```

This compact JSON is reformatted for display; the verbatim model text remains
in the [branch record](../results/direction3_context_updates/agent_noise_repair/branches/closed_noise_reset/branch.json).
It is valid by step4 and stops at5. The action simulator confirms delivery at
cost4. With the road open, the same interventions recover A. This is one
controlled simulated-agent example, not a general live-agent success rate.

## Math example: one given quantity changes

### Exact original user prompt

```text
Ben has 4 tubes of blue paint and 3 tubes of yellow paint. Jasper has half as many tubes of blue paint as Ben, and three times as many tubes of yellow paint as Ben. How many tubes of paint does Jasper have?
Solve step by step. End with "#### <numeric answer>" on a separate line.
```

### Exact updated user prompt

```text
Ben has 8 tubes of blue paint and 3 tubes of yellow paint. Jasper has half as many tubes of blue paint as Ben, and three times as many tubes of yellow paint as Ben. How many tubes of paint does Jasper have?
Solve step by step. End with "#### <numeric answer>" on a separate line.
```

Only Ben's blue-paint count changes4->8. Yellow remains3; the half/three-times
relations and answer-format instruction remain unchanged. Alternating these
two prompt strings after steps5/12/19 produces the observed13->11->13 sequence.
The original11 is not yet visible before step5 in that particular branch.
