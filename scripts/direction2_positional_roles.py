"""Measure coordination of unedited variable names in the archived positional probes."""

import argparse
import ast
from collections import Counter
from pathlib import Path
import re

import numpy as np
import sentencepiece as spm

from scripts.direction2_archive_paths import archived_output
from exp_code.positional_intervention.analyze import read_json, require, sha256, validate_probe, write_csv, write_json
from exp_code.positional_intervention.run_batch import ROOT


def expression(canvas):
    """Identify the complete return expression even when a later assertion is cut off."""
    definitions = list(re.finditer(r'^([ \t]*)def dict_filter\(\s*d\s*,\s*n\s*\)\s*:\s*$', canvas, re.MULTILINE))
    if len(definitions) != 1:
        return {'valid': False, 'reason': 'missing or ambiguous function header'}
    header = definitions[0]
    returns = []
    for line in canvas[header.end():].splitlines():
        if line.strip() and len(line) - len(line.lstrip()) <= len(header.group(1)):
            break
        if line.lstrip().startswith('return '):
            returns.append(line.strip()[7:].strip())
    if len(returns) != 1:
        return {'valid': False, 'reason': 'missing or ambiguous return expression'}
    source = returns[0]
    try:
        node = ast.parse(source, mode='eval').body
    except SyntaxError:
        return {'valid': False, 'reason': 'incomplete expression', 'source': source}
    if not isinstance(node, ast.DictComp) or len(node.generators) != 1:
        return {'valid': False, 'reason': 'different expression', 'source': source}
    target = node.generators[0].target
    if not isinstance(target, ast.Tuple) or len(target.elts) != 2 or not all(isinstance(x, ast.Name) for x in target.elts):
        return {'valid': False, 'reason': 'different binding pattern', 'source': source}
    key, value = (x.id for x in target.elts)
    if key == value or {key, value} & {'d', 'n'}:
        return {'valid': False, 'reason': 'colliding bindings', 'source': source}
    expected = ast.parse(f'{{{key}: {value} for {key}, {value} in d.items() if {value} >= n}}', mode='eval').body
    return {'valid': ast.dump(expected) == ast.dump(node), 'source': source, 'key': key, 'value': value}


def probability_bounds(arrays, step_index, position, ids):
    tokens = arrays['top_ids'][step_index, position]
    probs = arrays['top_probs'][step_index, position].astype(float)
    require(len(set(tokens)) == len(tokens) == len(probs) and np.isfinite(probs).all()
            and np.all((0 <= probs) & (probs <= 1)) and np.all(probs[:-1] >= probs[1:]), 'Invalid top list')
    present = np.isin(tokens, ids)
    low = float(probs[present].sum())
    high = min(1., low + float(probs[-1]) * (len(ids) - int(present.sum())))
    return low, high


def baseline_role_sites(tokenizer, canvas_ids, expr, anchors):
    if not expr['valid']:
        return {}
    key, value = expr['key'], expr['value']
    fragments = [('return{', None), (key, 'key'), (':', None), (value, 'value'),
                 ('for', None), (key, 'key'), (',', None), (value, 'value'),
                 ('ind.items()if', None), (value, 'value'), ('>=n}', None)]
    pattern = ''.join(s for s, _ in fragments)
    pieces = []
    indices = []
    for p, tid in enumerate(canvas_ids):
        raw = tokenizer.id_to_piece(int(tid))
        if re.fullmatch(r'<0x[0-9A-Fa-f]{2}>', raw):
            raw = chr(int(raw[3:-1], 16))
        piece = ''.join(raw.replace('▁', ' ').split())
        pieces.append(piece)
        indices.extend([p] * len(piece))
    text = ''.join(pieces)
    if text.count(pattern) != 1:
        return {}
    start = text.index(pattern)
    sites = {}
    for fragment, role in fragments:
        end = start + len(fragment)
        if role:
            pos = indices[start]
            if indices[end-1] != pos or pieces[pos] != fragment:
                return {}
            sites[pos] = role
        start = end
    mirrors = {sum(anchors) - p for p in sites}
    complete = len(sites) == len(mirrors) == 5 and len(set(sites) | mirrors) == 10
    if not complete or (mirrors | set(sites)) & set(anchors) or min(mirrors) < 0 or max(mirrors) >= len(canvas_ids):
        return {}
    return sites


def run(study, align_from_baseline=False):
    prefix = 'positional_roles_aligned' if align_from_baseline else 'positional_roles'
    plan = study / (prefix + '_plan.json')
    require(sha256(plan) == (study / (prefix + '_plan.sha256')).read_text().strip(), 'Changed analysis spec')
    spec = read_json(plan)
    sources = study / 'archived_analysis/archived_responses.json'
    require(sha256(sources) == spec['archive_sha256'], 'Changed archive inventory')
    model_path = Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint']) / 'tokenizer.model'
    tokenizer = spm.SentencePieceProcessor(model_file=str(model_path))
    ids = {}
    for role, word in [('key', 'k'), ('value', 'v')]:
        pieces = [word, '▁' + word]
        ids[role] = [tokenizer.piece_to_id(p) for p in pieces]
        require([tokenizer.id_to_piece(t) for t in ids[role]] == pieces, 'Missing native single-token spelling')
    fixed = {p: role for role, positions in spec['roles'].items() for p in positions}
    midpoint_twice = sum(spec['anchor_rows'])
    require(len(set(fixed) | {midpoint_twice - p for p in fixed}) == 10, 'Role sites overlap distance controls')
    position_rows, comparison_rows, files = [], [], {}
    for name, entry in read_json(sources).items():
        source = archived_output(entry['source'])
        require(sha256(source/'position_report.json') == entry['report_sha256'], 'Changed probe report')
        report, branches, _, arrays, _ = validate_probe(source)
        require(report['case_id'] == 'mbpp:277' and report['seed'] == 100008
                and [report['source_position'], report['target_position']] == spec['anchor_rows'], 'Foreign probe')
        files[name] = {'source': str(source), 'report_sha256': entry['report_sha256'], 'branches': {}}
        for b in ('baseline', 'forward', 'reverse'):
            files[name]['branches'][b] = {f: sha256(source/b/f) for f in ('branch.json', 'mbpp-277.npz')}
        base = arrays['baseline']
        base_branch = branches['baseline']
        base_expr = expression(base_branch['decoded_canvas'])
        role_sites = baseline_role_sites(tokenizer, base['after'][-1], base_expr, spec['anchor_rows']) if align_from_baseline else fixed
        targets = sorted(role_sites or fixed)
        alignment = {p: tokenizer.id_to_piece(int(base['after'][-1, p])).lstrip('▁') for p in targets}
        aligned = bool(role_sites) and base_expr['valid'] and all(t == base_expr[role_sites[p]] for p, t in alignment.items())
        step_index = report['base_completed_step']
        for branch in ('forward', 'reverse'):
            actual = arrays[branch]
            meta = branches[branch]
            positions = {}
            for p in targets:
                role = (role_sites or fixed)[p]
                for group, pos in [('role', p), ('mirror', midpoint_twice - p)]:
                    a, b = probability_bounds(actual, step_index, pos, ids[role])
                    c, d = probability_bounds(base, step_index, pos, ids[role])
                    row = dict(probe=name, branch=branch, first_followup=step_index+1, role=role,
                               role_position=p, group=group, position=pos, aligned=aligned,
                               edited_low=a, edited_high=b, baseline_low=c, baseline_high=d,
                               delta_low=a-d, delta_high=b-c)
                    for field in ('sampled', 'after', 'accepted'):
                        row['baseline_'+field] = int(base[field][step_index, pos])
                        row['edited_'+field] = int(actual[field][step_index, pos])
                        row['changed_'+field] = row['baseline_'+field] != row['edited_'+field]
                    position_rows.append(row)
                    positions[group, p] = row
            summary = dict(probe=name, branch=branch, aligned=aligned, baseline_role_tokens=alignment,
                           anchor=report['anchor_token_id'], first_followup=step_index+1,
                           baseline_focus_stop=base_branch['focus_stopped'], edited_focus_stop=meta['focus_stopped'],
                           baseline_endpoint_step=base_branch['completed_step'], edited_endpoint_step=meta['completed_step'])
            for group in ('role', 'mirror'):
                rows = [positions[group,p] for p in targets]
                for bound in ('low', 'high'):
                    summary[group+'_mean_'+bound] = sum(r['delta_'+bound] for r in rows) / len(rows)
                for field in ('sampled', 'after', 'accepted'):
                    summary[group+'_changed_'+field] = sum(r['changed_'+field] for r in rows)
            lower = summary['role_mean_low'] - summary['mirror_mean_high']
            upper = summary['role_mean_high'] - summary['mirror_mean_low']
            short = lower > 0 and all(positions['role',p]['delta_low'] > 0 for p in targets)
            long = upper < 0 and all(positions['role',p]['delta_high'] < 0 for p in targets)
            summary.update(role_minus_mirror_low=lower, role_minus_mirror_high=upper)
            summary['early_pattern'] = ('unaligned' if not aligned else 'concerted_shortening' if short
                                        else 'concerted_lengthening' if long else 'mixed_or_unresolved')
            edited_expr = expression(meta['decoded_canvas'])
            differences = np.flatnonzero(base['after'][-1] != actual['after'][-1]).tolist()
            terminal = meta['focus_stopped'] and base_branch['focus_stopped']
            endpoint = 'unclassified_expression'
            if edited_expr['valid'] and base_expr['valid']:
                same = (edited_expr['key'], edited_expr['value']) == (base_expr['key'], base_expr['value'])
                endpoint = 'same_binders' if same else 'consistent_rename'
            summary.update(endpoint=endpoint, terminal=terminal, baseline_expression=base_expr, edited_expression=edited_expr,
                           final_text_equal=base_branch['decoded_canvas']==meta['decoded_canvas'],
                           endpoint_token_differences=differences, endpoint_differences_outside_roles=sorted(set(differences)-set(targets)))
            comparison_rows.append(summary)
    out = study / prefix
    out.mkdir()
    write_csv(out/'position_events.csv', position_rows)
    categories = {col: dict(Counter(r[col] for r in comparison_rows)) for col in ('early_pattern', 'endpoint')}
    write_json(out/'summary.json', dict(plan_sha256=sha256(plan),analysis_sha256=sha256(Path(__file__)),
        tokenizer_sha256=sha256(model_path),spelling_ids=ids,source_hashes=files,counts=categories,
        n_native_terminal_pairs=sum(r['terminal'] for r in comparison_rows), comparisons=comparison_rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--align-from-baseline', action='store_true')
    args = parser.parse_args()
    run(args.study.resolve(), args.align_from_baseline)
