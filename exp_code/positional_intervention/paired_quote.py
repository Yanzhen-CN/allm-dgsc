"""Compare each quote intervention with the baseline from the same breakpoint."""

from pathlib import Path

import numpy as np

from .analyze import analyze_probe, read_json, require, sha256, write_csv, write_json
from .analyze_reproducibility import FIELDS, compare_event_files


def translation_scores(edited, templates, direction, tolerance):
    """Rows are tokens, columns are positions. k=+1 translates the baseline right."""
    def centered(values):
        values = np.asarray(values, dtype=np.float64)
        return values - values.mean(axis=1, keepdims=True)

    edited = centered(edited)
    profiles = {k: centered(values) for k, values in templates.items()}
    distances = {k: float(np.sqrt(np.mean((edited - profile) ** 2)))
                 for k, profile in profiles.items()}
    observed = edited - profiles[0]
    fits = {0: distances[0]}
    fractions = {}
    for k in (-1, 1):
        target = profiles[k] - profiles[0]
        energy = float(np.sum(target ** 2))
        fraction = float(np.clip(np.sum(observed * target) / energy, 0, 1)) if energy else None
        fractions[k] = fraction
        fits[k] = float(np.sqrt(np.mean((observed - (fraction or 0) * target) ** 2)))
    margin = min(fits[0], fits[-direction]) - fits[direction]
    best = min(fits.values())
    winners = [k for k, distance in fits.items() if distance - best <= tolerance]
    return {
        'rmse_left': distances[-1], 'rmse_unshifted': distances[0], 'rmse_right': distances[1],
        'intended_margin': margin, 'intended_wins': margin > tolerance,
        'closest_offset': winners[0] if len(winners) == 1 else None,
        'fitted_intended_rmse': fits[direction], 'fitted_opposite_rmse': fits[-direction],
        'best_fraction_toward_intended': fractions[direction], 'best_fraction_toward_opposite': fractions[-direction],
    }


def neighbor_score(baseline, edited, definition, direction):
    positions = definition['positions']
    tokens = definition['neighbor_tokens']
    for observation in (baseline, edited):
        require(observation['phase'] == definition['phase'] and
                observation['completed_step'] == definition['completed_step'], 'Wrong measurement time')
    require(all(x - k not in (42, 43) and 36 <= x - k <= 49
                for x in positions for k in (-1, 0, 1)), 'Edited position or missing template support')

    def matrix(observation, offset):
        rows = {(row['position'], row['token_id']): row for row in observation['records']}
        wanted = [[rows[x - offset, token] for x in positions] for token in tokens]
        require(all(row['active_at_last_step'] for group in wanted for row in group),
                'Inactive focus in primary observation')
        return np.array([[row['probability'] for row in group] for group in wanted])

    observation = matrix(edited, 0)
    templates = {k: matrix(baseline, k) for k in definition['candidate_offsets']}
    tolerance = definition['tie_tolerance']
    result = translation_scores(observation, templates, direction, tolerance)
    result['tokens'] = {
        str(token): translation_scores(observation[i:i+1], {k: a[i:i+1] for k, a in templates.items()},
                                       direction, tolerance)
        for i, token in enumerate(tokens)
    }
    return result


def decision(processes):
    """Three technical repeats. Eligibility is a baseline measurement in each process."""
    if len(processes) != 3 or any(p['status'] not in ('complete', 'skipped') for p in processes):
        return 'incomplete'
    eligible = [p for p in processes if p['status'] == 'complete']
    if len(eligible) < 2:
        return 'insufficient_eligible_processes'
    wins = [all(p['directions'][d]['neighbor_score']['intended_wins'] for d in ('forward', 'reverse'))
            for p in eligible]
    if all(wins):
        return 'recurred'
    return 'mixed_across_processes' if any(wins) else 'did_not_recur'


def paired_measurements(probe, native_dir, output, definition):
    """Validate native agreement through the observed baseline and score the frozen step."""
    report = read_json(probe / 'position_report.json')
    require(all(report[k] for k in ('restored_base_state', 'restored_base_trace', 'restored_cache_identity')),
            'Incomplete restoration')
    stem = report['case_id'].replace(':', '-')
    focus_path = probe / 'baseline' / (stem + '.npz')
    native_path = native_dir / 'native_events.npz'
    parity = compare_event_files(native_path, focus_path, focus=report['focus'])
    baseline_end = report['branches']['baseline']['completed_step']
    require(parity['equal'] and set(parity['compared_fields']) == set(FIELDS) and
            parity['common_steps'] == list(range(1, baseline_end + 1)) and not parity['only_second_steps'],
            'Observed probe baseline differs from its own native trace')
    output.mkdir()
    write_json(output / 'baseline_native.json', parity)
    evidence = analyze_probe(probe, output / 'probe_analysis')
    baseline_status = evidence['branches']['baseline']
    gate = read_json(native_dir / 'gate.json')
    native_stop = gate['focus_stop_step']
    reached = native_stop is not None and native_stop <= baseline_end
    require(reached == baseline_status['focus_stopped'] and (not reached or native_stop == baseline_end),
            'Baseline stopping disagrees with native gate')
    using = {name: read_json(probe / name / 'position_trace.json') for name in ('baseline', 'forward', 'reverse')}
    def primary_prediction(name):
        return next(obs for obs in using[name] if obs['phase'] == definition['phase']
                    and obs['completed_step'] == definition['completed_step'])

    result = {
        'status': 'complete', 'probe': str(probe), 'saved_controls': evidence['saved_controls'],
        'native_focus_stop': native_stop, 'branches': evidence['branches'], 'directions': {},
        'native_trace_sha256': sha256(native_path), 'probe_baseline_sha256': sha256(focus_path),
        'restored': True, 'checks': report['checks'],
    }
    with np.load(focus_path, allow_pickle=False) as baseline_npz:
        last_canvas = baseline_npz['after'][-1]
    for name, sign in [('forward', 1), ('reverse', -1)]:
        branch = evidence['branches'][name]
        edit = report['branches'][name]['edit']
        require((edit['source_position'], edit['target_position']) == ((42, 43) if sign == 1 else (43, 42))
                and edit['fraction'] == 1 and edit['token_id'] == 12234, 'Unexpected dose or direction')
        both_stopped = baseline_status['focus_stopped'] and branch['focus_stopped']
        with np.load(probe / name / (stem + '.npz'), allow_pickle=False) as values:
            differing = np.flatnonzero(values['after'][-1] != last_canvas).tolist()
        result['directions'][name] = {
            'neighbor_score': neighbor_score(primary_prediction('baseline'), primary_prediction(name), definition, sign),
            'requested_mass': edit['requested_delta'], 'actual_source_loss': edit['actual_source_loss'],
            'actual_target_gain': edit['actual_destination_gain'],
            'source_loss_minus_request': edit['actual_source_loss'] - edit['requested_delta'],
            'target_gain_minus_request': edit['actual_destination_gain'] - edit['requested_delta'],
            'mass_error': edit['actual_anchor_mass_error'], 'both_focus_stopped': both_stopped,
            'paired_native_stop_delta': branch['completed_step'] - baseline_end if both_stopped else None,
            'last_observed_canvas_differences': differing,
            'native_final_focus_text_equal': branch['decoded_equal_baseline'] if both_stopped else None,
        }
    write_json(output / 'paired_measurements.json', result)
    return result


def save_summary(root, state):
    """Update the run-level report after each outcome, including skips and errors."""
    write_json(root / 'status.json', state)
    lines = ['# Paired full-dose quote replication', '',
             f"Job {state['job_id']} is at stage **{state['stage']}**.",
             'Three planned fresh processes share one H100. The primary comparison uses the '
             'first model prediction after the edit and the baseline from the same process.', '',
             '| Process | Outcome | Baseline quote p(42), p(43) | Forward margin | Reverse margin |',
             '|---|---|---|---:|---:|']
    rows = []
    for name, block in state['primary'].items():
        probabilities = block.get('eligibility', {}).get('anchor_probabilities', [])
        masses = ', '.join(f'{p:.5g}' for p in probabilities) or '—'
        margins = ['—', '—']
        for i, direction in enumerate(('forward', 'reverse')):
            if direction in block.get('directions', {}):
                d = block['directions'][direction]
                margins[i] = f"{d['neighbor_score']['intended_margin']:.6g}"
                rows.append(dict(process=name, direction=direction, requested_mass=d['requested_mass'],
                                 actual_source_loss=d['actual_source_loss'], actual_target_gain=d['actual_target_gain'],
                                 paired_native_stop_delta=d['paired_native_stop_delta'],
                                 native_final_focus_text_equal=d['native_final_focus_text_equal'],
                                 **{k: v for k, v in d['neighbor_score'].items() if k != 'tokens'}))
        reason = ', '.join(block.get('eligibility', {}).get('reasons', []))
        cell = block['status'] + (' (' + reason + ')' if reason else '')
        lines.append(f"| {name} | {cell} | {masses} | {margins[0]} | {margins[1]} |")
    eligible = sum(p['status'] == 'complete' for p in state['primary'].values())
    skipped = sum(p['status'] == 'skipped' for p in state['primary'].values())
    lines.extend(['', f'Validated interventions {eligible}/3. Eligibility skips {skipped}/3.',
                  f"The frozen rule gives **{state['decision']}**. "
                  f"The conditional prompt stage is **{state['holdout']['status']}**.", '',
                  'Margins above 1e-12 favor a partial or full shift in the intended direction '
                  'over both zero shift and a fitted shift in the opposite direction. Magnitudes are '
                  'in probability units. Per-token scores and partial shifts are in each paired measurement file.'])
    if rows:
        write_csv(root / 'primary_directions.csv', rows)
        lines.extend(['', '| Process | Direction | Mass requested / lost / gained | Native focus stop difference | Final canvas0 text equal |',
                      '|---|---|---|---:|---|'])
        for row in rows:
            stop = row['paired_native_stop_delta']
            equal = row['native_final_focus_text_equal']
            dose = ' / '.join(f"{row[k]:.5g}" for k in ('requested_mass', 'actual_source_loss', 'actual_target_gain'))
            lines.append(f"| {row['process']} | {row['direction']} | {dose} | "
                         f"{stop if stop is not None else 'censored'} | {equal if equal is not None else 'censored'} |")
    if state.get('error'):
        lines.extend(['', 'The run recorded this error.', '', '`' + state['error'] + '`'])
    for name, block in state['primary'].items():
        if block['status'] == 'complete':
            relative_probe = Path(block['probe']).relative_to(root)
            lines.extend(['', f"{name} [paired measurements]({name}/paired/paired_measurements.json), "
                          f"[position heatmaps]({name}/paired/probe_analysis/position_heatmaps.png), "
                          f"[centroids]({name}/paired/probe_analysis/centroids.png), "
                          f"[accepted and sampled tokens]({name}/paired/probe_analysis/canvas_changes.json), "
                          f"[raw branches]({relative_probe}/)."])
    for case, item in state['holdout'].get('cases', {}).items():
        lines.extend(['', f"{case} was recorded as **{item['status']}**."])
    lines.extend(['', 'Each block contributes one technical repeat of MBPP277. Native stop '
                  'differences concern denoising steps. Final comparisons cover canvas 0.', ''])
    report = root / 'REPORT.md'
    tmp = report.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(report)
