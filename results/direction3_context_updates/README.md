# Direction 3 evidence

Controlled context updates during DiffusionGemma generation; no training.

| Archive | Observed evidence |
| --- | --- |
| [First updates](round1/README.md) | Math and code contract updates with SC retain/reset controls. |
| [Continuous reversal](reversal/README.md) | Observed11->13->11; exact same-context rebind. |
| [Original-context SC controls](sc_controls/README.md) | Sixteen completed conditions; remainder deferred. |
| [Fixed-time cycles](environment_initial/README.md) | Delivered updates produce13->11->13; first agent update fails. |
| [Agent timing](agent_boundaries/README.md) | Early SC reset helps; late reset and explicit notice fail. |
| [Late agent repair](agent_noise_repair/README.md) | Joint local canvas noise/global SC reset enables valid rerouting in a matched worker; unchanged-world and repeat controls pass. |

[Exact prompt pairs](../../docs/DIRECTION3_PROMPT_EXAMPLES.md) distinguish
prompt changes from separate canvas/SC interventions. Agent actions execute
in a deterministic sandbox after generation. Configurations and repeats reuse
source prompts and seeds; these are case demonstrations, not population rates.
