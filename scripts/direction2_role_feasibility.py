"""Screen unchanged native generations for measurable repeated-identifier interventions."""

import argparse
import ast
import builtins
from collections import Counter, defaultdict
import keyword
from pathlib import Path
import re

import numpy as np
import sentencepiece as spm

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_csv, write_json
from exp_code.positional_intervention.run_batch import ROOT


COMPS = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)
NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
IDENT = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')


def first_function(text):
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode()))
    for i, line in enumerate(lines):
        if not re.match(r'^def [A-Za-z_]\w*\(', line):
            continue
        end = i+1
        while end < len(lines) and (not lines[end].strip() or lines[end][0].isspace()):
            end += 1
        try:
            module = ast.parse(''.join(lines[i:end]))
        except SyntaxError:
            continue
        if len(module.body) == 1 and isinstance(module.body[0], ast.FunctionDef):
            return module.body[0], offsets[i:end+1]
    return None, []


def bindings(func):
    nodes = list(ast.walk(func))
    used = {n.id for n in nodes if isinstance(n,ast.Name)} | {n.arg for n in nodes if isinstance(n,ast.arg)}
    used.update(n.attr for n in nodes if isinstance(n,ast.Attribute))
    used.update(n.name for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef)))
    if any(isinstance(n,NESTED) and n is not func for n in nodes):
        return [], used
    groups, shadowed = [], set()
    for comp in (n for n in nodes if isinstance(n,COMPS)):
        targets=[n for gen in comp.generators for n in ast.walk(gen.target) if isinstance(n,ast.Name)]
        shadowed.update(n.id for n in targets)
        if len(comp.generators)!=1 or any(isinstance(n,COMPS) and n is not comp for n in ast.walk(comp)):
            continue
        ignored={id(n) for n in ast.walk(comp.generators[0].iter)}
        for bind in targets:
            uses=[n for n in ast.walk(comp) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)
                  and n.id==bind.id and id(n) not in ignored]
            if sum(n.id==bind.id for n in targets)==1 and len(uses)>=2:
                groups.append((bind.id,bind,uses))
    if not any(isinstance(n,(ast.Global,ast.Nonlocal)) for n in nodes):
        writes,reads=defaultdict(list),defaultdict(list)
        for n in nodes:
            if isinstance(n,ast.arg):
                writes[n.arg].append(n)
            if isinstance(n,ast.Name):
                (reads if isinstance(n.ctx,ast.Load) else writes)[n.id].append(n)
        for name,ws in writes.items():
            if len(ws)==1 and len(reads[name])>=2 and name not in shadowed:
                groups.append((name,ws[0],reads[name]))
    return groups,used


def surface_index(document, offsets, func):
    raw = document.text.encode()
    index = {}
    inside = set()
    end = offsets[func.end_lineno-1]+func.end_col_offset
    for pos,piece in enumerate(document.pieces):
        require(raw[piece.begin:piece.end] == piece.surface.encode(), 'Foreign tokenizer byte offset')
        b = piece.surface.encode()
        if not b.strip():
            continue
        start = piece.begin + len(b)-len(b.lstrip())
        stop = piece.end - (len(b)-len(b.rstrip()))
        if offsets[0] <= start and stop <= end:
            inside.add(pos)
            index[start,stop] = pos
    return index,inside


def top_names(tokenizer, tokens, probs):
    require(np.isfinite(probs).all() and np.all((probs>=0)&(probs<=1)) and
            np.all(probs[:-1]>=probs[1:]) and len(set(tokens))==len(tokens)==16, 'Invalid saved top-16')
    masses=defaultdict(float)
    for token,p in zip(tokens,probs,strict=True):
        piece=tokenizer.id_to_piece(int(token)).removeprefix('▁')
        if IDENT.fullmatch(piece):
            masses[piece]+=float(p)
    return masses


def examine(tokenizer, final, event, member, step, terminal):
    doc=tokenizer.decode(final.tolist(),return_type='proto')
    function,offsets=first_function(doc.text)
    counts=Counter()
    if function is None:
        return dict(reason='no complete function',counts=counts,eligible=[])
    groups,used=bindings(function)
    index,inside=surface_index(doc,offsets,function)
    require(inside and np.array_equal(final[sorted(inside)],event['after'][terminal,member,sorted(inside)]),
            'Function tokens differ between native generation and its traced terminal canvas')
    active=not event['stop'][:step,member].any() and bool(event['active'][step,member])
    rows, structural=[],[]
    for original,bind,uses in groups:
        counts['repeated_bindings']+=1
        def position(node):
            start=offsets[node.lineno-1]+node.col_offset
            return index.get((start,start+len(original.encode())))
        b=position(bind)
        use=[position(n) for n in sorted(uses,key=lambda n:(n.lineno,n.col_offset))]
        if b is None or None in use or len(set([b,*use])) != len(use)+1:
            continue
        counts['single_token_bindings']+=1
        chosen=use[:2]; mirrors=[2*b-p for p in chosen]
        if any(p not in inside or p in [b,*use] for p in mirrors):
            continue
        counts['distance_controls_available']+=1
        site=dict(function=function.name,name=original,binder=b,uses=chosen,mirrors=mirrors,all_uses=use)
        structural.append(site)
        if not active or event['accepted'][step-1,member,b]:
            continue
        counts['active_and_binder_unaccepted']+=1
        masses=[top_names(tokenizer,event['top_ids'][step-1,member,p],event['top_probs'][step-1,member,p])
                for p in (b,*chosen)]
        if masses[0][original]<.01:
            continue
        counts['original_binder_supported']+=1
        for alt,prob in sorted(masses[0].items()):
            if alt in used or keyword.iskeyword(alt) or hasattr(builtins,alt) or prob<.01:
                continue
            pair=[min(masses[0][original],prob,v[original],v[alt]) for v in masses[1:]]
            if max(pair)>=.01:
                rows.append(dict(**site,alternative=alt,score=max(pair),support_by_use=pair,
                    original_mass=[m[original] for m in masses],alternative_mass=[m[alt] for m in masses]))
        if any(r['binder']==b and r['name']==original for r in rows):
            counts['supported_binding_and_alternative']+=1
    return dict(function=function.name,focus_active_at_step_2=bool(active),terminal_step=terminal+1,counts=dict(counts),
                structural=structural,eligible=rows)


def signature(r):
    return (r['function'],r['name'],r['binder'],*r['uses'],*r['mirrors'],r['alternative'])


def run(study, output=None):
    plan=study/'role_feasibility_plan.json'
    require(sha256(plan)==(study/'role_feasibility_plan.sha256').read_text().strip(), 'Changed feasibility design')
    spec=read_json(plan)
    path=ROOT/read_json(study/'plan.json')['config']['previous_study']/ 'job-14229213'
    load=read_json(path/'loading/loading_validation.json')
    batch=[c['id'] for c in load['generation']['batch']]
    require(batch==spec['cases'] and load['generation']['seed']==100008, 'Unexpected source batch')
    checkpoint=Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])
    tokenizer=spm.SentencePieceProcessor(model_file=str(checkpoint/'tokenizer.model'))
    records=read_json(path/'status.json')['primary']
    processes,hashes={},{}
    for proc in spec['processes']:
        rec=records[proc]
        require(rec['status']=='complete' and rec['restored'] and all(rec['checks'].values()),'Unvalidated archive')
        p=next(path/proc/key for key in rec['gate_hashes'] if key.endswith('mbpp_gate/native_events.npz'))
        gate=p.parent/'gate.json'
        require(all(sha256(f)==rec['gate_hashes'][str(f.relative_to(path/proc))] for f in (p,gate)) and
                all(read_json(gate)['checks'].values()),'Changed native gate or trace')
        native=p.parent/'native_tokens.npy'
        dt=np.load(native,allow_pickle=False)[:,:256]
        with np.load(p,allow_pickle=False) as archive:
            event={k:archive[k] for k in ('after','step','canvas','stop','active','accepted','top_ids','top_probs')}
        require(dt.shape==(4,256) and not np.any(event['canvas']) and
                np.array_equal(event['step'],np.arange(len(event['step']))),'Unexpected native event coverage')
        processes[proc]={}
        for member,case in enumerate(batch):
            stops=np.flatnonzero(event['stop'][:,member] & event['active'][:,member])
            terminal=int(stops[0]) if len(stops) else len(event['step'])-1
            require(len(stops)>0 or terminal+1==read_json(gate)['max_denoising_steps'] and event['active'][terminal,member],
                    'No final first-canvas state for this member')
            unit=examine(tokenizer,dt[member],event,member,spec['step'],terminal)
            unit['terminal_step']=terminal+1
            unit['native_endpoint_reason']='adaptive' if len(stops) else 'step_cap'
            processes[proc][case]=unit
        hashes[proc]=dict(events=sha256(p),native_tokens=sha256(native),gate=sha256(gate),source=str(p.parent))
    common={}
    for case in batch:
        values=[{signature(r):r for r in cases[case]['eligible']} for cases in processes.values()]
        keys=set.intersection(*(set(v) for v in values))
        common[case]=sorted([dict(**values[0][k],worst_process_score=min(v[k]['score'] for v in values)) for k in keys],
                            key=lambda r:(-r['worst_process_score'],r['binder'],r['alternative']))
    out=output if output is not None else study/'role_feasibility'
    out.mkdir()
    compact=[dict(process=proc,case=case,function=u.get('function'),native_stop=u['terminal_step'],
                  endpoint_reason=u['native_endpoint_reason'],unavailable_reason=u.get('reason'),
                  candidates=len(u['eligible']),common_candidates=len(common[case]),**u['counts'])
             for proc,cases in processes.items() for case,u in cases.items()]
    columns=list(dict.fromkeys(k for r in compact for k in r))
    write_csv(out/'case_counts.csv',[{k:r.get(k,0) for k in columns} for r in compact])
    write_json(out/'summary.json',dict(plan_sha256=sha256(plan),script_sha256=sha256(Path(__file__)),
               tokenizer_sha256=sha256(checkpoint/'tokenizer.model'),native_sources=hashes,processes=processes,common=common,
               scope='Baseline support only. Every window refers to actual first-canvas native output and top-16 predictions.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.study.resolve(),args.output)
