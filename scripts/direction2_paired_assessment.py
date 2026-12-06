"""Summarize the frozen shifts, observed stops and distinct breakpoints of a finished run."""

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_csv, write_json
from exp_code.positional_intervention.paired_quote import decision


def assess(study, output):
    job = read_json(study/'submission.json')['job_id']
    run = study/f'job-{job}'
    state = read_json(run/'status.json')
    blocks = state['primary']
    require(state['stage'] == 'complete' and state['decision'] == decision(list(blocks.values())),
            'The primary study has to finish before aggregation')
    output.mkdir(parents=True, exist_ok=False)
    tokens = read_json(study/'frozen.json')['config']['primary_measurement']['neighbor_tokens']
    groups, focus_groups, rows = {}, {}, []
    for name, block in blocks.items():
        manifest = read_json(run/name/'manifest.json')
        attempt = manifest['attempts'][-1]
        breakpoint = run/name/attempt['path']/'items/t2_quote_full/breakpoint_identity.json'
        identity = sha256(breakpoint)
        require(identity == block['breakpoint_sha256'], 'Saved breakpoint identity changed')
        groups.setdefault(identity, []).append(name)
        saved_rows = run/name/attempt['path']/'mbpp_gate/prefill_2_watched_rows.npz'
        require(sha256(saved_rows) == block['gate_hashes'][str(saved_rows.relative_to(run/name))],
                'Saved focus logits changed')
        with np.load(saved_rows, allow_pickle=False) as watched:
            logits = watched['sc_logits']
            require(logits.ndim == 2 and logits.shape[0] == 14 and logits.dtype == np.float32,
                    'Unexpected focus window')
            focus_digest = hashlib.sha256(logits.tobytes()).hexdigest()
        focus_groups.setdefault(focus_digest, []).append(name)
        if block['status'] == 'skipped':
            continue
        measurement = read_json(run/name/'paired/paired_measurements.json')
        require(measurement['directions'] == block['directions'] and measurement['restored']
                and all(all(v.values()) for v in measurement['saved_controls'].values()),
                'Incomplete paired evidence')
        canvas = read_json(run/name/'paired/probe_analysis/canvas_changes.json')
        for condition in ('forward','reverse'):
            direction = measurement['directions'][condition]
            score = direction['neighbor_score']
            window = next(r for r in canvas if r['branch'] == condition and r['completed_step'] == 3
                          and r.get('region') == 'unedited_window')
            rows.append(dict(process=name, direction=condition, baseline_stop=block['native_focus_stop'],
                         branch_last_step=block['branches'][condition]['completed_step'],
                         focus_stopped=block['branches'][condition]['focus_stopped'],
                         final_text_equal=direction['native_final_focus_text_equal'],
                         last_canvas_changed_positions=direction['last_observed_canvas_differences'],
                         step3_unedited_window_sampled_changes=window['sampled_changed_count'],
                         step3_unedited_window_acceptance_changes=window['accepted_changed_count'],
                         step3_unedited_window_canvas_changes=window['after_changed_count'],
                         source_loss=direction['actual_source_loss'], target_gain=direction['actual_target_gain'],
                         gain_minus_request=direction['target_gain_minus_request'],
                         intended_margin=score['intended_margin'], fitted_fraction=score['best_fraction_toward_intended'],
                         **{f'margin_{t}': score['tokens'][str(t)]['intended_margin'] for t in tokens}))
    write_json(output/'assessment.json', dict(job=job, decision=state['decision'], primary_slots=len(blocks),
               validated=sum(b['status']=='complete' for b in blocks.values()),
               skipped=sum(b['status']=='skipped' for b in blocks.values()),
               breakpoint_identity_groups=groups, focus_step2_logits_36_to_49_groups=focus_groups,
               holdout=state['holdout']['status'], directions=rows,
               aggregation_source_sha256=sha256(Path(__file__)),
               scope='Same prompt and seed. Window counts cover all twelve unedited watched rows.'))
    if not rows:
        return
    write_csv(output/'direction_details.csv', rows)
    figure, axes = plt.subplots(4, 1, figsize=(7.2, 7.2), sharex=True, layout='constrained')
    names = list(blocks)
    series = [('intended_margin', 'Three tokens pooled'), (f'margin_{tokens[0]}', 'return'),
              (f'margin_{tokens[1]}', 'Opening brace'), (f'margin_{tokens[2]}', 'Newline')]
    for axis, (field, label) in zip(axes, series):
        axis.axhline(0, color='0.55', lw=.9)
        for direction, offset, color, marker in [('forward', -.09, '#0072b2', 'o'), ('reverse', .09, '#b24800', 's')]:
            points = [row for row in rows if row['direction'] == direction]
            axis.scatter([names.index(row['process'])+offset for row in points], [row[field] for row in points],
                         c=color, marker=marker, label=direction.capitalize(), zorder=3)
        axis.set_ylabel(label)
        axis.ticklabel_format(style='sci', axis='y', scilimits=(-2,2))
        axis.grid(axis='y',alpha=.15)
    axes[0].legend(loc='best', ncols=2, frameon=False)
    axes[-1].set_xticks(np.arange(len(names)), [key.replace('_',' ').capitalize() +
                         (' (ineligible)' if blocks[key]['status']=='skipped' else '') for key in names])
    axes[-1].set_xlim(-.45, len(names)-.55)
    figure.suptitle('MBPP277 · Directional fit at step 3\nPositive margins favor the requested shift', fontsize=13)
    figure.savefig(output/'neighbor_margins.png', dpi=165)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assess(args.study.resolve(), args.output.resolve())
