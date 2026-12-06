"""Apply the frozen MBPP464 relocation rule to the three original H100 traces."""
import argparse
import ast
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import sentencepiece as spm

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from scripts.direction2_constructs_late import select, source_span
from scripts.direction2_constructs_ops import first_function


ROOT = Path(__file__).resolve().parents[1]


def matches(ids, block):
    windows = np.lib.stride_tricks.sliding_window_view(ids,len(block))
    return np.flatnonzero(np.all(windows==block,axis=1)).tolist()


def first(rows, key):
    return next((r['step'] for r in rows if r[key]),None)


def screen(archive_root, entry, design, late, spec, tok, block):
    base=archive_root/entry['attempt']
    require(sha256(archive_root/entry['manifest'])==entry['manifest_sha256'] and
            all(sha256(base/f)==v for f,v in entry['files'].items()),'Archive identity changed')
    g=base/'mbpp_gate'
    case=read_json(base/'case.json')
    gate=read_json(g/'gate.json')
    require([c['id'] for c in case['batch']]==design['cases'] and case['seed']==gate['seed']==late['seed']
            and gate['status']=='passed' and all(gate['checks'].values()),'Foreign batch or failed archive gate')
    require(read_json(g/'prefill_1_full_identity.json')==read_json(g/'prefill_2_full_identity.json'),
            'Fresh prefill identities disagree')
    raw=np.load(g/'native_tokens.npy',allow_pickle=False)
    terminal=raw[:,:gate['canvas_length']]
    require(raw.shape==(4,1024) and terminal.shape==(4,256)
            and np.array_equal(raw,np.load(g/'traced_native_tokens.npy',allow_pickle=False))
            and np.array_equal(terminal,np.load(g/'debugger_tokens.npy',allow_pickle=False)),
            'Native and debugger tokens disagree')
    with np.load(g/'native_events.npz') as data, np.load(g/'debugger_events.npz') as check:
        require(set(data.files)==set(check.files)-{'position_offsets'}
                and all(np.array_equal(data[k],check[k]) for k in data.files),'Archived parity mismatch')
        events={k:data[k] for k in ('step','after','sampled','accepted','stop','active')}
    m=late['focus']
    require(case['batch'][m]['id']==late['case']=='mbpp:464' and design['member']==m,'Unexpected member')
    chosen, decisions=select(tok,terminal,events,late,spec)
    decisions_by_step={row['step']:row for row in decisions}
    active=np.flatnonzero(events['active'][:,m])
    require(len(active)>0 and np.array_equal(active,np.arange(len(active))) and
            np.array_equal(events['step'],np.arange(len(events['step']))) and
            np.array_equal(events['after'][active[-1],m],terminal[m]), 'Incorrect native horizon or final tokens')
    ref,terminal_reason=source_span(tok,terminal[m],late)
    target=ref[0] if ref is not None else None
    terminal_code=tok.decode(terminal[m].tolist())
    func,_=first_function(terminal_code)
    trajectory=[]
    for i in active.tolist():
        t=i+1
        current=events['after'][i,m]
        emitted=matches(current,block)
        sampled=matches(events['sampled'][i,m],block)
        accepted=[s for s in emitted if events['accepted'][i,m,s:s+len(block)].all()]
        here,_=source_span(tok,current,late)
        row=dict(process=entry['process'],step=t,adaptive_stop=bool(events['stop'][i,m]),
                 sampled_starts=sampled,emitted_starts=emitted,fully_accepted_starts=accepted,
                 aligned_current_start=here[0] if here is not None else None,
                 current_function_contains_block=here is not None,
                 fully_accepted_in_current_function=bool(here is not None and events['accepted'][i,m,here[0]:here[1]].all()),
                 at_terminal_accepted=target in accepted if target is not None else None,
                 eligible=decisions_by_step.get(t,{}).get('eligible'),
                 eligibility_reason=decisions_by_step.get(t,{}).get('reason'))
        trajectory.append(row)
    record=dict(process=entry['process'],attempt=entry['attempt'],active_steps=len(active),
                native_end='adaptive' if trajectory[-1]['adaptive_stop'] else 'step cap',
                first_sampled_anywhere=first(trajectory,'sampled_starts'),
                first_emitted_anywhere=first(trajectory,'emitted_starts'),
                first_fully_accepted_anywhere=first(trajectory,'fully_accepted_starts'),
                first_aligned_current=first(trajectory,'current_function_contains_block'),
                first_fully_accepted_in_current_function=first(trajectory,'fully_accepted_in_current_function'),
                terminal_registered_span=[ref[0],ref[1]] if ref else None,
                first_accepted_at_terminal_span=first(trajectory,'at_terminal_accepted'),
                terminal_reason=terminal_reason, terminal_function=ast.unparse(func) if func is not None else None,
                terminal_decoded_canvas=terminal_code,eligible_steps=[q['step'] for q in decisions if q['eligible']],
                first_eligible=chosen[0] if chosen else None,geometry=chosen[1] if chosen else None,
                ineligible_reason_counts=dict(Counter(q['reason'] for q in decisions if not q['eligible'])),
                frozen_decisions=decisions)
    return record,trajectory


def run(study, out, archive_root):
    protocol=read_json(study/'archive_protocol.json')
    late=read_json(study/'late_design.json')
    require(sha256(study/'late_design.json')==protocol['late_design_sha256'] and
            sha256(ROOT/'scripts/direction2_constructs_late.py')==protocol['source_function_sha256'],
            'Eligibility rule changed')
    require(sha256(archive_root/protocol['spelling_source'])==protocol['spelling_source_sha256'],'Token spelling changed')
    tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
    block=protocol['source_spelling']
    require(len(block)==10 and tok.decode(block)==late['condition'],'Registered literal spelling differs')
    spec=read_json(study/'design.json')['sequence']
    reports=[]; traces=[]
    for entry in protocol['processes']:
        record,steps=screen(archive_root,entry,protocol,late,spec,tok,block)
        reports.append(record);traces.extend(steps)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'summary.json',dict(study='retrospective untreated H100 MBPP464',unique_prompts=1,
               processes=len(reports),protocol_sha256=sha256(study/'archive_protocol.json'),
               script_sha256=sha256(__file__),reports=reports))
    with (out/'steps.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(traces[0]));writer.writeheader();writer.writerows(traces)
    print('process | active steps | sampled | emitted | fully accepted | terminal span | first eligible')
    for row in reports:
        print(row['process'],*(row[k] for k in ('active_steps','first_sampled_anywhere','first_emitted_anywhere',
                  'first_fully_accepted_anywhere','terminal_registered_span','first_eligible')),sep=' | ')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--archive-root', type=Path, default=ROOT,
                     help='Directory containing the archived outputs tree')
    a=cli.parse_args()
    run(a.study, a.out, a.archive_root)
