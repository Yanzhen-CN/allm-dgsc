# Moving a conditional through canvas and self-conditioning

Job job-14272003. 4/4 validated comparisons and 0 eligibility skips on one prompt and seed.

First native follow-up at completed step 4. Cells show conditional tokens at their target out of 12.

| Worker | Layout | Neither | Canvas only | SC only | Both | SC-only full region | Joint full region |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | native_left | 1 | 1 | 12 | 12 | True | True |
| 1 | reserved_right | 2 | 2 | 11 | 12 | False | True |
| 2 | reserved_right | 2 | 2 | 11 | 12 | False | True |
| 2 | native_left | 1 | 1 | 12 | 12 | True | True |

Native left had 2 eligible workers. Moving SC alone recovered the full rearrangement beyond the unchanged branch in 2. Adding SC to the canvas move recovered it beyond canvas alone in 2. The joint edit was uniquely successful in 0.

Reserved right had 2 eligible workers. Moving SC alone recovered the full rearrangement beyond the unchanged branch in 0. Adding SC to the canvas move recovered it beyond canvas alone in 2. The joint edit was uniquely successful in 2.

[First-step token counts for all four cells](first-step-cells.png)

The native-left comparison moves the conditional and its initializer across an independent assignment. The rightward comparison moves the conditional alone on a shared, prepared canvas. The layouts test different geometric interventions. Counts of repeats and steps do not add prompts. The endpoint table gives isolated fixture tests and final text only when the branch reached a terminal state.
