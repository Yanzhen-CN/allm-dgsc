# Does moving a whole block of self-conditioning move the generated code?

On one `clip_high` prompt, moving the model’s self-conditioning (SC) for a conditional it had already generated changed the final statement order. The effect survived native stopping in two fresh workers with seed 100008. An earlier canvas edit on the same prompt produced the same final text as its control. The two experiments used different breakpoints and donor blocks. The four arms at the **same** step-3 breakpoint identify what moving SC added. [Step-2 endpoints](../results/direction2/block-relocation/prefix/analysis/endpoints.csv) · [Step-3 endpoints and decoded functions](../results/direction2/block-relocation/block/analysis/endpoints.csv)

## Canvas and prefix alignment at step 2

Job **14271922** ran both layouts in both workers, with zero eligibility skips, 20 trajectories and 44 observed follow-up steps. The edit put a 12-token conditional six slots to the right and filled the vacated slots with the six-token line `dummy = 0`. At the first native follow-up, the row-zero layout emitted 0/12 target tokens and 0/6 filler tokens. Preserving the native prefix gave 11/12 and 1/6. In both layouts, the scaffold control and keyword-plus-filler control had the same counts as the full edit. All 18 destination and filler rows accepted their sample. None of the four full edits satisfied the registered placement criterion. The row-zero edit stopped at step 5 and its scaffold at 4. Both aligned branches stopped at 4. Each pair emitted identical final text. [Frozen design](../results/direction2/block-relocation/prefix/frozen/protocol.json) · [Per-position observations](../results/direction2/block-relocation/prefix/analysis/first-step-positions.csv) · [Trajectories](../results/direction2/block-relocation/prefix/analysis/conditional_trajectories.png)

## Moving native self-conditioning at step 3

Job **14272003** ran both layouts in both workers, with zero eligibility skips, 28 trajectories and 66 observed follow-up steps. Each worker restored the same source state before each arm. The SC move permuted the native embedding rows fed to the model and the matching full-vocabulary logits. The SC-only arm kept its layout’s canvas fixed. Counts below are the 12 conditional tokens emitted at the requested destination on **step 4**, after one native follow-up. Both workers produced the tabulated counts. [Frozen design](../results/direction2/block-relocation/block/frozen/protocol.json) · [Per-position measurements](../results/direction2/block-relocation/block/analysis/first_step_rows.csv)

| Layout | Neither moved | Canvas only | SC only | Canvas and SC |
|---|---:|---:|---:|---:|
| Move the initializer and conditional left across the existing `unused = 0` line | 1 | 1 | 12 | 12 |
| Move the conditional right across six prepared slots | 2 | 2 | 11 | 12 |

In the native-left layout, SC alone and the joint edit reproduced the entire 23-token rearrangement at step 4. In the rightward layout, all arms started with a second copy of the native `unused = 0` line after the conditional. Moving the block placed that copy in the vacated rows. SC alone reproduced 17/18 tokens at step 4 and all 18 at step 5. Moving both reproduced all 18 at step 4. The layouts differ in preparation and in whether the initializer moves. [First-step plot](../results/direction2/block-relocation/block/analysis/first-step-cells.png) · [Trajectory table](../results/direction2/block-relocation/block/analysis/steps.csv)

In both layouts, SC alone and the joint edit ended with the requested function order. SC alone stopped at step 6 and the joint edit at 5. At step 4, SC alone changed one acceptance decision and one emitted position outside the moved region in each layout relative to its own control. The joint edit changed neither outside-region emitted positions nor acceptance decisions at that step. All terminal functions passed the three isolated fixture examples. The experiment measured placement on one prompt and recorded native stopping steps. Independent-prompt generalization, benchmark accuracy and runtime gains remain open. [Paired stops and extracted functions](../results/direction2/block-relocation/block/analysis/endpoints.csv) · [Step-level comparisons](../results/direction2/block-relocation/block/analysis/steps.csv)

## Verification and reproduction

Both jobs used the BF16 checkpoint, native stopping, the original four-prompt batch and an H100 PCIe. Both workers in each job passed loading and native generation, GSM, original MBPP and custom-batch parity, identity-copy, repeat and restoration checks. A fresh CPU replay of the raw worker outputs regenerated all 12 published tables, summaries, figures and reports byte for byte. [Step-2 validation](../results/direction2/block-relocation/prefix/closure.json) · [Step-3 validation](../results/direction2/block-relocation/block/closure.json) · [File checksums and original paths](../results/direction2/SOURCES.tsv)

From a clone, the first command audits the compact results with the Python 3.11+ standard library. On Insomnia, the second also replays the two raw jobs into a temporary directory using the pinned experimental environment. It restores the historical code from this branch and its Git history, reads the original data, and compares every regenerated artifact with the published file.

```bash
python3 scripts/verify_direction2_blocks.py
repo=/insomnia001/depts/edu/users/wt2358/projects/allm-dgsc
py=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
"$py" -B scripts/verify_direction2_blocks.py --raw-checkout "$repo"
```

The two frozen source directories include each study’s collector, scorer, tests, launcher, protocol and the small CPU records consumed by its registration gate. The file index maps them back to the original `outputs/<study>/` layout. Native reruns also require the original checkpoint and the historical raw fixture and gate files named in the protocols. The prefix freeze lists all 295 shared execution-file identities. Six differing shared files come from commit `03072ba7`, and the historical collection helper and recovery test come from `c0acbace`. The full loading-validation record is a raw input in the original checkout. [Prefix source and hashes](../results/direction2/block-relocation/prefix/frozen/freeze.json) · [Block-SC source and hashes](../results/direction2/block-relocation/block/frozen/freeze.json)
