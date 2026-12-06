"""Measure native token support at the original and proposed MBPP guard positions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json


def support(token, ids, probabilities):
    require(len(ids) == len(set(ids.tolist())) == len(probabilities) == 16,
            'Incomplete or duplicated top-16 trace')
    require(np.all(np.isfinite(probabilities)) and np.all((0 <= probabilities) & (probabilities <= 1))
            and np.all(probabilities[:-1] >= probabilities[1:]), 'Invalid top-16 probabilities')
    matches = np.flatnonzero(ids == token)
    if len(matches):
        rank = int(matches[0]) + 1
        probability = float(probabilities[rank - 1])
        return rank, probability, probability
    return None, 0., float(probabilities[-1])


def summarize(rows):
    groups = []
    for step in sorted({r['observed_step'] for r in rows}):
        for span in ('original_block', 'moved_block', 'filler'):
            arm = [r for r in rows if r['observed_step'] == step and r['span'] == span]
            for subset in ('all', 'changed_at_breakpoint'):
                data = arm if subset == 'all' else [r for r in arm if r['changed_at_breakpoint']]
                row = dict(observed_step=step, span=span, subset=subset, rows=len(data))
                if data:
                    row.update(top_1=sum(r['rank'] == 1 for r in data),
                               in_top_16=sum(r['rank'] is not None for r in data),
                               sampled_matches=sum(r['sampled_matches'] for r in data),
                               emitted_matches=sum(r['emitted_matches'] for r in data),
                               accepted=sum(r['accepted'] for r in data),
                               mean_p_lower=sum(r['p_lower'] for r in data) / len(data),
                               mean_p_upper=sum(r['p_upper'] for r in data) / len(data))
                groups.append(row)
    return groups


def analyze(study, out):
    design = read_json(study / 'archive_support_plan.json')
    cal = study / 'archive-windows/late-eligibility.json'
    require(sha256(cal) == design['eligibility_sha256'], 'Historical eligibility changed')
    late = read_json(study / 'late_design.json')
    root = Path(__file__).resolve().parents[1]
    archive = root / read_json(study / 'archive_window_plan.json')['archive']
    units, all_rows = [], []
    for choice in read_json(cal):
        t = choice['selected']
        if t is None:
            continue
        gate = archive / choice['archived_process']
        events = gate / 'native_events.npz'
        require(sha256(events) == choice['native_sha256'], 'Trace identity changed')
        require(all(read_json(gate / 'gate.json')['checks'].values()), 'Missing historical gate')
        m = late['focus']
        geo = choice['geometry']
        s, k = geo['start'], geo['width']
        spans = [('original_block', s, geo['block']), ('moved_block', s + k, geo['block']),
                 ('filler', s, geo['filler'])]
        rows = []
        with np.load(events) as data:
            e = {key: data[key] for key in ('step', 'before', 'after', 'active', 'top_ids', 'top_probs',
                                            'sampled', 'accepted', 'stop')}
        base = e['after'][t - 1, m]
        require(np.array_equal(base[s:s + len(geo['block'])], geo['block'])
                and e['accepted'][t - 1, m, s:s + len(geo['block'])].all(),
                'Original conditional was not fully accepted')
        require(np.array_equal(base, e['before'][t, m]) and not e['stop'][t - 1, m]
                and e['active'][t, m], 'Next step does not continue unchanged active canvas')
        for i in (t - 1, t):
            require(int(e['step'][i]) == i and e['active'][i, m], 'Foreign step')
            for span, start, tokens in spans:
                for offset, token in enumerate(tokens):
                    pos = start + offset
                    rank, lo, hi = support(token, e['top_ids'][i, m, pos], e['top_probs'][i, m, pos])
                    rows.append(dict(process=choice['archived_process'], breakpoint=t, observed_step=i + 1,
                                     span=span, position=pos, target_id=token, native_breakpoint_id=int(base[pos]),
                                     changed_at_breakpoint=int(base[pos]) != token, rank=rank, p_lower=lo,
                                     p_upper=hi, sampled_matches=int(e['sampled'][i, m, pos]) == token,
                                     emitted_matches=int(e['after'][i, m, pos]) == token,
                                     accepted=bool(e['accepted'][i, m, pos])))
        units.append(dict(process=choice['archived_process'], breakpoint=t, native_sha256=sha256(events),
                          next_step_is_native_stop=bool(e['stop'][t, m]), groups=summarize(rows)))
        all_rows.extend(rows)
    out.mkdir()
    write_json(out / 'summary.json', dict(plan_sha256=sha256(study / 'archive_support_plan.json'),
               code_sha256=sha256(Path(__file__)), units=units, scope=design['scope']))
    if all_rows:
        with (out / 'rows.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    analyze(args.study, args.out)
