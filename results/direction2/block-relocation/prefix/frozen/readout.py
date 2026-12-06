"""Validate both layouts against raw native traces and their own scaffold controls."""
from pathlib import Path

import numpy as np
import sentencepiece as spm

from alignment import ROOT, STUDY, fixture_geometry, layouts, paired_plan, policy
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from scripts.direction2_constructs_ops import ast_readout, edited_canvas
from scripts.direction2_constructs_report import (arrays, compare_processes, functional, make_plots,
                                                  native_checks, table, unit_analysis)


def tokenizer():
    checkpoint = Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])
    return spm.SentencePieceProcessor(model_file=str(checkpoint/'tokenizer.model'))


def common_canvas(native, geo):
    common = np.asarray(native).copy()
    start = geo.get('common_write_start', 0)
    end = len(geo['scaffold'])
    common[start:end] = geo['scaffold'][start:]
    require(common[:end].tolist() == geo['scaffold'], 'Common layout differs from its specified canvas')
    return common


def preflight():
    p = policy()
    parent = ROOT/p['parent']
    plan = paired_plan(read_json(parent/'design.json'), p)
    tok = tokenizer()
    fixture, original = fixture_geometry(tok, plan, p)
    member, step = p['member'], p['completed_step']
    screens = []
    for index in (1, 2):
        folder = parent/f"job-{p['parent_job']}"/f'worker_{index}'
        with np.load(folder/'custom_gate/native_events.npz', allow_pickle=False) as native:
            canvas = native['after'][step-1, member]
            active = native['active'][step-1, member] and not native['stop'][step-1, member]
        archive = read_json(folder/'sequence_clip_high/geometry.json')
        require(canvas.tolist() == archive['native_canvas'] and original == archive['geometry'],
                'Archived untreated canvas or tokenizer geometry changed')
        screen, pairs = layouts(canvas, active, original, p)
        require(screen['eligible'], 'Archived development fixture no longer matches')
        tests = {}
        for name, geo in pairs.items():
            baseline = common_canvas(canvas, geo)
            start, width, length = geo['start'], geo['width'], geo['length']
            details = {}
            for arm in plan['sequence']['branches']:
                after = edited_canvas(baseline, geo, arm)
                require(np.array_equal(after[:start], baseline[:start]) and
                        np.array_equal(after[start+width+length:], baseline[start+width+length:]), 'Edit escaped its rows')
                func = ast_readout(tok.decode(after.tolist()), fixture, plan['sequence'])
                details[arm] = dict(changed_rows=np.flatnonzero(baseline != after).tolist(),
                                    function=func['source'], isolated_examples=functional(func['source'], tuple(fixture['tests'])))
                if arm in ('block_and_declaration', 'repeat_combined'):
                    require(after[start:start+width].tolist() == geo['filler'] and
                            after[start+width:start+width+length].tolist() == geo['block'] and
                            func['declaration_immediately_before'] and details[arm]['isolated_examples'] == 'passed',
                            'Incorrect imposed full edit')
            if name == 'native_prefix':
                require(np.array_equal(canvas[:p['header_end_exclusive']], baseline[:p['header_end_exclusive']]),
                        'Native prefix was not preserved')
            tests[name] = dict(block_source=start, destination=start+width, filler_start=start,
                               block_tokens=length, filler_tokens=width, common_write_start=geo.get('common_write_start',0),
                               common_write_end_exclusive=len(geo['scaffold']),
                               native_rows_changed=int(np.count_nonzero(canvas != baseline)), arms=details)
        screens.append(dict(historical_worker=index, eligibility=screen, layouts=tests))
    write_json(STUDY/'cpu-preflight.json',dict(status='passed', observed='untreated step 2 and imposed inputs only',
               checkpoint_tokenizer_sha256=sha256(Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'),
               protocol_sha256=sha256(STUDY/'protocol.json'), screens=screens))


def decision(pair_results):
    expected = {(i, layout) for i in (1, 2) for layout in ('row_zero','native_prefix')}
    require(len(pair_results) <= 4, 'Unexpected extra primary result')
    by_pair = {(r['worker'],r['layout']):r['meets_criterion'] for r in pair_results}
    require(len(by_pair) == len(pair_results) and set(by_pair) <= expected, 'Invalid or duplicated comparison')
    if set(by_pair) != expected:
        return 'incomplete_or_ineligible'
    aligned = sum(by_pair[i,'native_prefix'] for i in (1,2))
    if aligned == 0:
        return 'no_aligned_retention'
    if aligned == 1:
        return 'mixed_aligned_retention'
    if any(by_pair[i,'row_zero'] for i in (1,2)):
        return 'retention_in_both_layouts'
    return 'replicated_alignment_specific_retention'


def first_step(folder, unit, geo):
    rows = []
    for arm in unit['branches']:
        branch = folder/arm
        first = read_json(branch/'observations.json')[0]
        imposed = read_json(branch/'edit.json')['after']['canvas']
        idx, member = first['step']-1, unit['member']
        with np.load(branch/'events.npz', allow_pickle=False) as trace:
            sampled = trace['sampled'][idx,member]
            accepted = trace['accepted'][idx,member]
            emitted = trace['after'][idx,member]
        require(np.array_equal(emitted,first['canvas']), 'Readout canvas differs')
        for region, start, ids in (('filler',geo['start'],geo['filler']),
                                   ('destination',geo['start']+geo['width'],geo['block'])):
            probabilities = first['expected_token_probabilities']['declaration' if region=='filler' else 'destination']
            for k,token in enumerate(ids):
                row=start+k
                rows.append(dict(arm=arm,step=first['step'],region=region,row=row,target=token,imposed=imposed[row],
                                 probability=probabilities[k],sampled=int(sampled[row]),accepted=bool(accepted[row]),
                                 emitted=int(emitted[row]),sampled_match=sampled[row].item()==token,
                                 emitted_match=emitted[row].item()==token))
    return rows


def transport(folder):
    records = read_json(folder/'decode_transport/calls.json')
    require(records and all(r['stage']=='verified' and sha256(folder/'decode_transport'/r['file'])==r['sha256']
                            for r in records), 'Invalid native token transport')
    require(records[0]['sha256']==sha256(folder/'loading/native_tokens.npy'), 'Smoke and recorded token transport differ')


def replay(run, out):
    from gemma.gm.text._tokenizer import Gemma4Tokenizer
    p=policy()
    reg=run/'registration'
    plan=paired_plan(read_json(reg/'design.json'),p)
    require(sha256(reg/'design.json')==p['reference_hashes']['design.json'] and
            read_json(reg/'collection_freeze.json')['protocol_sha256']==sha256(STUDY/'protocol.json'),
            'Foreign collection or design')
    tok=tokenizer()
    _,original=fixture_geometry(tok,plan,p)
    st=Gemma4Tokenizer.special_tokens
    ends=tuple(int(x) for x in (st.EOS,st.END_OF_TURN,st.BEGIN_OF_TOOL_RESPONSE))
    workers,units,measurements,steps,endpoints,positions={},{},[],[],[],[]
    placement = read_json(run/'placement.json')
    assigned = {g['uuid'] for g in placement['gpus']}
    for index in (1,2):
        folder=run/f'worker_{index}'
        if not (folder/'worker.json').exists():
            workers[str(index)]=dict(status='unstarted')
            continue
        state=read_json(folder/'worker.json')
        workers[str(index)]=dict(status=state['status'],gates=state['gates'])
        if state['status']!='complete':
            continue
        require(state['collection_freeze_sha256']==sha256(reg/'collection_freeze.json') and
                state['protocol_sha256']==sha256(STUDY/'protocol.json') and
                list(state['units'])==p['worker_order'][str(index)], 'Worker identity or layout order changed')
        transport(folder)
        workers[str(index)]['verified']=native_checks(folder,ends)
        checked = workers[str(index)]['verified']
        require(len(assigned) == 1 and {g['uuid'] for g in checked['gpus']} == assigned and
                checked['checkpoint_sha256'] == sha256(folder/'loading/checkpoint.json'),
                'Checkpoint or physical GPU differs from the recorded worker')
        native=arrays(folder/'custom_gate/native_events.npz')
        idx,member=p['completed_step']-1,p['member']
        clean=native['after'][idx,member]
        elig,pair=layouts(clean,native['active'][idx,member] and not native['stop'][idx,member],original,p)
        require(elig==state['eligibility']==read_json(folder/'eligibility.json'),'Eligibility differs from raw native trace')
        workers[str(index)]['eligibility']=elig
        for name in p['worker_order'][str(index)]:
            entry=state['units'][name]
            if not elig['eligible']:
                require(entry['status']=='skipped_eligibility' and not (folder/name).exists(),'Invalid eligibility skip')
                continue
            unit=read_json(folder/name/'unit.json')
            g=pair[name]
            saved_geo=read_json(folder/name/'geometry.json')
            require(entry['status']==unit['status']=='complete' and all(unit['checks'].values()) and
                    unit['member']==member and unit['preparation']==name and unit['breakpoint']==idx+1 and
                    saved_geo['geometry']==g and saved_geo['native_canvas']==clean.tolist(),'Paired unit metadata differs')
            before=read_json(folder/name/'scaffold/edit.json')['before']['canvas']
            require(before==common_canvas(clean,g).tolist(),'Scaffold, preserved prefix or tail differs')
            audited=unit_analysis(index,folder/name,unit,plan,native,tok,ends)
            steps.extend(audited.pop('steps')); endpoints.extend(audited['arms'])
            units[f'{index}/{name}']=audited
            points=first_step(folder/name,unit,g)
            positions.extend(dict(worker=index,layout=name,**row) for row in points)
            arms={a['arm']:a for a in audited['arms']}
            full=arms['block_and_declaration']
            passed=full['first_joint'] and not arms['scaffold']['first_joint'] and not arms['keyword_and_declaration']['first_joint']
            points=[row for row in points if row['arm']=='block_and_declaration']
            counts={group:{key:sum(bool(row[key]) for row in points if row['region']==group)
                           for key in ('sampled_match','emitted_match','accepted')}
                    for group in ('filler','destination')}
            measurements.append(dict(worker=index,layout=name,meets_criterion=bool(passed),imposed_joint=full['imposed_joint'],
                    first_joint=full['first_joint'],scaffold_joint=arms['scaffold']['first_joint'],
                    keyword_joint=arms['keyword_and_declaration']['first_joint'],first_counts=counts,
                    full_stop=full['stop'],full_end=full['last_step'],scaffold_end=arms['scaffold']['last_step'],
                    final_equal=full.get('final_text_equal'),final_joint=full['last_joint'],function_tests=full['fixture_tests']))
    cross=compare_processes(run,workers,plan) if all(w.get('verified') for w in workers.values()) else None
    summary=dict(job=run.name, protocol_sha256=sha256(STUDY/'protocol.json'), collection_sha256=sha256(reg/'collection_freeze.json'),
                 workers=workers, fresh_process_comparison=cross, primary=measurements, decision=decision(measurements),
                 completed_layouts=len(measurements),planned_layouts=4,distinct_planned_prompts=1,
                 skipped_layouts=sum(2 for w in workers.values() if w.get('eligibility',{}).get('eligible') is False),
                 observed_branch_steps=len(steps), units=units)
    out.mkdir()
    table(out/'steps.csv',steps); table(out/'endpoints.csv',endpoints); table(out/'first-step-positions.csv',positions)
    if steps:
        make_plots(out,[dict(row,study='fixed_scaffold',case='clip_high / '+row['study']) for row in steps])
    write_json(out/'summary.json',summary)
    lines=['# Prefix-aligned conditional relocation', '',
           f"Job {run.name.removeprefix('job-')} has {len(measurements)}/4 validated layout comparisons on one prompt and one seed. "
           f"Eligibility skips: {summary['skipped_layouts']}. Decision: `{summary['decision']}`.", '',
           '| Worker | Layout | Block tokens emitted at target (of 12) | Filler tokens emitted (of 6) | Full edit / scaffold end | Final text equals scaffold |',
           '|---|---|---:|---:|---|---|']
    for row in measurements:
        counts=row['first_counts']
        lines.append(f"| {row['worker']} | {row['layout']} | {counts['destination']['emitted_match']} | "
                     f"{counts['filler']['emitted_match']} | {row['full_end']} / {row['scaffold_end']} | {row['final_equal']} |")
    lines.extend(['','Counts refer to the first native follow-up. A missing worker or eligibility skip provides no treatment outcome. '
                  'Workers repeat the same prompt. Final function checks use the isolated fixture examples.'])
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(summary['decision'],len(measurements),'validated layout comparisons,',len(steps),'native follow-ups',flush=True)
    return summary
