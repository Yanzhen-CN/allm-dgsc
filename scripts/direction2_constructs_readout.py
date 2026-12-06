"""Replay the verified construct panel and its registered reverse-sign decision on CPU."""
import argparse
from pathlib import Path

import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_csv, write_json
from scripts.direction2_constructs_report import analyze


def followup_decision(summary):
    prepared = summary['decisions']['fixed_scaffold']
    instances = prepared['instances']
    expected = {(worker, case) for worker in (1, 2) for case in ('clip_low', 'clip_high')}
    observed = {(row['worker'], row['case']) for row in instances}
    if observed != expected or len(instances) != len(expected) or prepared['measured'] != len(expected):
        return 'incomplete_primary'
    for worker in ('1', '2'):
        record = summary['workers'].get(worker, {})
        if record.get('status') != 'complete' or not record.get('verified'):
            return 'incomplete_primary'
    passed = sum(row['case_criterion'] for row in instances)
    require(passed == prepared['criterion_met'], 'Inconsistent prepared-conditional count')
    if passed == len(expected) and prepared['across_both_processes_and_planned_cases'] is True:
        return 'triggered'
    return 'not_triggered'


def first_step_positions(folder, worker, case):
    geometry = read_json(folder / 'geometry.json')['geometry']
    member = read_json(folder / 'unit.json')['member']
    start = geometry['start']
    regions = (('declaration', start, geometry['filler']),
               ('destination', start + geometry['width'], geometry['block']))
    for arm in ('scaffold', 'keyword_and_declaration', 'block_and_declaration', 'repeat_combined'):
        branch = folder / arm
        imposed = read_json(branch / 'edit.json')['after']['canvas']
        first = read_json(branch / 'observations.json')[0]
        index = first['step'] - 1
        with np.load(branch / 'events.npz', allow_pickle=False) as events:
            emitted = events['after'][index, member]
            sampled = events['sampled'][index, member]
            accepted = events['accepted'][index, member]
            require(events['active'][index, member] and np.array_equal(emitted, first['canvas']),
                    'First-step activity or emitted canvas differs from the raw trace')
        for region, position, tokens in regions:
            for offset, token in enumerate(tokens):
                row = position + offset
                yield dict(worker=worker, case=case, arm=arm, step=first['step'], region=region,
                           position=row, expected_id=token, imposed_id=imposed[row],
                           expected_p=first['expected_token_probabilities'][region][offset],
                           sampled_id=int(sampled[row]), accepted=bool(accepted[row]), emitted_id=int(emitted[row]),
                           sampled_match=bool(sampled[row] == token), emitted_match=bool(emitted[row] == token))


def replay(study, run, out):
    analyze(study, run, out)
    summary_path = out / 'summary.json'
    summary = read_json(summary_path)
    decision = followup_decision(summary)
    rows = []
    for unit in summary['complete']:
        if unit['study'] == 'fixed_scaffold':
            worker = unit['worker']
            folder = run / f'worker_{worker}' / unit['unit']
            rows.extend(first_step_positions(folder, worker, unit['case']))
    write_csv(out / 'first-step-positions.csv', rows)
    panels = summary['decisions']
    write_json(out / 'next-test.json', dict(decision=decision, summary_sha256=sha256(summary_path),
               prepared=panels['fixed_scaffold'], natural_binding=panels['unmodified_native'],
               controlled_binding=panels['balanced_binding'], first_step_rows=len(rows)))
    print(f"{panels['fixed_scaffold']['measured']} prepared comparisons, {len(rows)} first-step rows, "
          f"reverse-sign follow-up {decision}")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', required=True, type=Path)
    cli.add_argument('--run', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    replay(args.study, args.run, args.out)
