"""Verify emitted tokens, actual SC transport, native gates and paired factorial contrasts."""
import ast
import hashlib
from pathlib import Path

import ml_dtypes
import numpy as np
import sentencepiece as spm

from block_sc import (CHANNELS,ROOT,STUDY,eligibility,expected,layout,matches,protocol,prove)
from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from exp_code.positional_intervention.position_math import probabilities
from scripts.direction2_constructs_ops import function_text
from scripts.direction2_constructs_report import (arrays,compare_processes,event_digest,functional,native_checks,
                                                 table,truncated_canvas)

CELLS=('neither','canvas_only','sc_only','both')


def structure(fn, name):
    if fn is None:
        return dict(conditional=False,intended_order=False)
    try:
        body=ast.parse(fn).body[0].body
    except (SyntaxError,IndexError,AttributeError):
        return dict(conditional=False,intended_order=False)
    patterns={ast.dump(ast.parse(code).body[0]):label for label,code in (
        ('U','unused = 0'),('A','y = x'),('B','if x > limit:\n    y = limit'),('R','return y'))}
    labels=[patterns.get(ast.dump(node),'other') for node in body]
    target=['A','B','U','R'] if name=='native_left' else ['U','A','U','B','R']
    return dict(conditional='B' in labels,intended_order=labels==target,statements=labels)


def plot_cells(out,comparisons):
    if not comparisons:
        return
    from matplotlib import pyplot as plt
    names=('native_left','reserved_right')
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.2),layout='constrained')
    for row,worker in enumerate((1,2)):
        for column,name in enumerate(names):
            ax=axes[row,column]
            match=next((c for c in comparisons if c['worker']==worker and c['layout']==name),None)
            ax.set_title(f"Worker {worker} · {name.replace('_',' ')}")
            if match is None:
                ax.text(.5,.5,'No eligible observation',ha='center',va='center',transform=ax.transAxes)
                ax.set_axis_off()
                continue
            c=match['cells']
            values=np.array([[c['neither']['conditional'],c['canvas_only']['conditional']],
                             [c['sc_only']['conditional'],c['both']['conditional']]])
            ax.imshow(values,vmin=0,vmax=12,cmap='Blues')
            ax.set_xticks([0,1],['Canvas fixed','Canvas moved'])
            ax.set_yticks([0,1],['SC fixed','SC moved'])
            for (y,x),v in np.ndenumerate(values):
                ax.text(x,y,f'{v}/12',ha='center',va='center',color='white' if v>6 else '#182939')
    fig.suptitle('Conditional tokens at the target after one native step')
    fig.savefig(out/'first-step-cells.png',dpi=160)
    plt.close(fig)


def donor_probabilities(folder,root,m,tokens):
    data=arrays(folder/'step3_donors.npz')
    result={}
    for j,pos in enumerate(data['positions']):
        for field in ('sc_logits','sc_embeddings'):
            row=data[field][j]
            require(row.dtype==np.uint16 and hashlib.sha256(row.tobytes()).hexdigest()==root[field]['rows'][m][pos],
                    'Raw donor bytes differ from native state')
        raw=data['sc_logits'][j].view(ml_dtypes.bfloat16).astype(np.float32)
        ps=probabilities(raw)
        result[int(pos)]={token:float(ps[token]) for token in tokens}
    return result


def check_ps(obs,event,idx,member,g,p):
    for key,(s,tokens) in expected(g,p).items():
        measured=np.asarray(obs['target_p'][key])
        require(len(measured)==len(tokens) and np.isfinite(measured).all() and
                np.all((measured>=0)&(measured<=1)),'Invalid probability')
        for i,token in enumerate(tokens):
            ids=event['top_ids'][idx,member,s+i]
            ps=event['top_probs'][idx,member,s+i]
            hit=np.flatnonzero(ids==token)
            if len(hit):
                require(abs(measured[i]-ps[hit[0]])<1e-4,'Probability differs from native top-16 trace')
            else:
                require(measured[i]<=ps[-1]+1e-4,'Probability exceeds native top-16 bound')


def score_unit(folder,worker,p,g,root,native,tok,tests,raw):
    unit=read_json(folder/'unit.json')
    require(read_json(folder/'geometry.json')==g and unit['status']=='complete' and unit['checks']['restore'] and
            all(unit['checks'][k+'_bitwise_equal'] for k in ('identity_copy','repeat_sc_only','repeat_both')) and
            list(unit['branches'])==p['arms'], 'Incomplete branch set or restoration')
    m=p['member']; t=p['step']
    common=read_json(folder/'common_rows.json')
    prove(root,common,m,g['prep'],True,True)
    ident=list(range(p['canvas_length']))
    audited=np.zeros(len(ident),bool); audited[g['start']:g['stop']]=True
    metrics=[]; endpoints=[]; positions=[]; first={}
    records={}
    for arm in p['arms']:
        path=folder/arm
        rec=read_json(path/'branch.json')
        require(rec==unit['branches'][arm] and all(sha256(path/f)==h for f,h in rec['files'].items()),
                'Incomplete raw evidence: '+str(path))
        obs=read_json(path/'observations.json'); ev=arrays(path/'events.npz')
        require(event_digest(ev)==rec['events'] and t<rec['last_step']<=t+p['horizon'] and
                len(ev['step'])==rec['last_step'] and len(obs)==rec['observed']==rec['last_step']-t and
                (rec['stop']!='horizon' or len(obs)==p['horizon']), 'Invalid trace or horizon')
        require(all(np.array_equal(ev[k][:t],v[:t]) for k,v in native.items()),'Different pre-intervention trace')
        if arm=='neither' and g['name']=='native_left':
            require(unit['checks']['unmodified_continuation_native'] and all(np.array_equal(ev[k],v[:len(ev[k])])
                    for k,v in native.items()),'Natural control differs from native generation')
        mapping=ident if arm=='identity_copy' else g['move']
        canvas,sc=CHANNELS[arm]
        imposed=read_json(path/'imposed_rows.json')
        prove(common,imposed,m,mapping,canvas,sc)
        require(np.array_equal(imposed['canvas'],ev['before'][t]), 'First native step received a different canvas')
        imposed_ps=read_json(path/'imposed_target_p.json')
        for key,(s,ids) in expected(g,p).items():
            predicted=[raw[g['prep'][mapping[i] if sc else i]][token] for i,token in enumerate(ids,start=s)]
            require(np.allclose(predicted,imposed_ps[key],atol=1e-7,rtol=1e-6),'Immediate donor probability differs')
        if arm=='neither':
            base_events=ev
            base_obs=obs
            base_rec=rec
        for j,o in enumerate(obs):
            i=t+j
            emitted=ev['after'][i,m]
            require(o['step']==i+1 and ev['active'][i,m] and np.array_equal(o['canvas'],emitted) and
                    bool(ev['stop'][i,m])==o['done'] and o['matches']==matches(emitted,g,p), 'Wrong observation')
            check_ps(o,ev,i,m,g,p)
            visible=not np.isin(emitted[:g['stop']],p['end_tokens']).any()
            row=dict(worker=worker,layout=g['name'],arm=arm,step=i+1,stopped=o['done'],
                     conditional=o['matches']['conditional'],region=o['matches']['region'],filler=o['matches']['filler'],
                     source=o['matches']['old_conditional'],sampled=matches(ev['sampled'][i,m],g,p)['conditional'],
                     target_p=float(np.mean(o['target_p']['conditional'])),original_p=float(np.mean(o['target_p']['old_conditional'])),
                     conditional_fraction=o['matches']['conditional']/len(p['parts']['conditional']),
                     raw_exact_region=o['matches']['region']==len(g['target']),region_visible=bool(visible),
                     exact_region=bool(visible and o['matches']['region']==len(g['target'])),observed_control=j<len(base_obs))
            if j<len(base_obs):
                for key in ('sampled','accepted','after'):
                    diff=ev[key][i,m]!=base_events[key][i,m]
                    row[key+'_changes']=int(diff.sum());row[key+'_outside']=int(diff[~audited].sum())
                base_mask=base_events['accepted'][i,m]; new=ev['accepted'][i,m]
                row.update(accepted_to_renoised=int((base_mask & ~new).sum()),renoised_to_accepted=int((~base_mask & new).sum()))
            metrics.append(row)
            if j==0:
                first[arm]=row
                for key in ('conditional','filler'):
                    start,ids=expected(g,p)[key]
                    for k,token in enumerate(ids):
                        pos=start+k
                        positions.append(dict(worker=worker,layout=g['name'],arm=arm,role=key,row=pos,expected=token,
                            before=int(ev['before'][i,m,pos]),sampled=int(ev['sampled'][i,m,pos]),
                            accepted=bool(ev['accepted'][i,m,pos]),emitted=int(emitted[pos]),p=o['target_p'][key][k]))
        reason='step_cap' if rec['last_step']>=unit['denoising_cap'] else 'adaptive' if obs[-1]['done'] else 'horizon'
        require(rec['focus_done']==obs[-1]['done'] and rec['stop']==reason, 'Wrong focus stop')
        final=tok.decode(truncated_canvas(obs[-1]['canvas'],p['end_tokens']).tolist()) if rec['stop']!='horizon' else None
        base_final=tok.decode(truncated_canvas(base_obs[-1]['canvas'],p['end_tokens']).tolist()) if base_rec['stop']!='horizon' else None
        fn=function_text(final,p['case'])[1] if final is not None else None
        endpoints.append(dict(worker=worker,layout=g['name'],arm=arm,last_step=rec['last_step'],stop=rec['stop'],
            exact_region=row['exact_region'],full_conditional=bool(obs[-1]['matches']['conditional']==len(p['parts']['conditional'])
                and not np.isin(obs[-1]['canvas'][:g['conditional_target']+len(p['parts']['conditional'])],p['end_tokens']).any()),
            final_text_equal=(final==base_final) if final is not None and base_final is not None else None,
            final_text=final,parsed_function=fn,structure=structure(fn,g['name']) if final is not None else None,
            fixture_tests=functional(fn,tests) if final is not None else 'censored'))
        records[arm]=rec
    for test,ref in [('identity_copy','neither'),('repeat_sc_only','sc_only'),('repeat_both','both')]:
        require(records[test]['events']==records[ref]['events'] and all(records[test]['files'][file]==records[ref]['files'][file]
                for file in ('observations.json','terminal.json','imposed_rows.json','imposed_target_p.json')),'Independent control replay failed')
    cells={arm:first[arm] for arm in CELLS}
    contrast=dict(worker=worker,layout=g['name'],cells=cells,
        sc_sufficient=cells['sc_only']['exact_region'] and not cells['neither']['exact_region'],
        sc_adds_to_canvas=cells['both']['exact_region'] and not cells['canvas_only']['exact_region'],
        joint_only=cells['both']['exact_region'] and not any(cells[n]['exact_region'] for n in ('neither','sc_only','canvas_only')))
    for key in ('target_p','conditional_fraction'):
        zero,ca,sc,both=[cells[arm][key] for arm in CELLS]
        contrast[key+'_contrasts']=dict(sc_alone=sc-zero,sc_added_to_canvas=both-ca,canvas_alone=ca-zero,
                                       both_vs_neither=both-zero,interaction=both-ca-sc+zero)
    return contrast,metrics,endpoints,positions


def replay(run,out):
    import sys
    p=protocol()
    sys.path.append(str(ROOT/p['prefix_study']))
    from readout import transport
    reg=run/'registration'
    require(sha256(reg/'design.json')==p['reference_hashes'][p['parent']+'/design.json'] and
            read_json(reg/'collection_freeze.json')['protocol_sha256']==sha256(STUDY/'protocol.json'),'Foreign registration')
    checks=read_json(run/'placement.json')
    verified_gpu={g['uuid'] for g in checks['gpus']}
    tokenpath=Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'
    tok=spm.SentencePieceProcessor(model_file=str(tokenpath))
    plan=read_json(reg/'design.json')
    tests=tuple(next(f for f in plan['sequence']['fixtures'] if f['name']==p['case'])['tests'])
    workers={}; primary=[]; skip=[]; steps=[]; endpoints=[]; positions=[]
    for i in p['workers']:
        folder=run/f'worker_{i}'
        if not (folder/'worker.json').exists():
            workers[str(i)]=dict(status='unstarted')
            continue
        st=read_json(folder/'worker.json')
        workers[str(i)]=dict(status=st['status'])
        if st['status']!='complete':
            continue
        require(st['protocol_sha256']==sha256(STUDY/'protocol.json') and
                st['collection_freeze_sha256']==sha256(reg/'collection_freeze.json') and list(st['units'])==p['order'][str(i)],
                'Foreign worker or layout order')
        transport(folder)
        gate=native_checks(folder,p['end_tokens'])
        require({g['uuid'] for g in gate['gpus']}==verified_gpu and gate['checkpoint_sha256']==sha256(folder/'loading/checkpoint.json'),
                'Wrong GPU or checkpoint')
        workers[str(i)]['verified']=gate
        native=arrays(folder/'custom_gate/native_events.npz')
        screen=eligibility(native,p)
        require(screen==read_json(folder/'eligibility.json')==st['eligibility'],'Invalid baseline eligibility')
        if screen['native_left']:
            root=read_json(folder/'step3_rows.json')
            require(np.array_equal(root['canvas'],native['after'][p['step']-1]) and root['step']==p['step'],'Foreign native step-3 donor')
            tokens={x for pattern in p['parts'].values() for x in pattern}
            raw=donor_probabilities(folder,root,p['member'],tokens)
        for name in p['order'][str(i)]:
            if not screen[name]:
                require(st['units'][name]['status']=='skipped_eligibility' and not (folder/name).exists(),'Invalid skip')
                skip.append(dict(worker=i,layout=name,checks=screen['checks']))
                continue
            comparison,rows,ends,pos=score_unit(folder/name,i,p,layout(p,name,screen['end']),root,native,tok,tests,raw)
            primary.append(comparison);steps.extend(rows);endpoints.extend(ends);positions.extend(pos)
    by_layout={}
    for name in ('native_left','reserved_right'):
        valid=[c for c in primary if c['layout']==name]
        by_layout[name]={'workers':len(valid),**{k:sum(c[k] for c in valid) for k in ('sc_sufficient','sc_adds_to_canvas','joint_only')}}
    cross=compare_processes(run,workers,plan)
    if cross is not None:
        for key,name in [('step3_native_state_equal','step3_identity.json'),('step3_native_rows_equal','step3_rows.json')]:
            paths=[run/f'worker_{i}'/name for i in p['workers']]
            cross[key]=sha256(paths[0])==sha256(paths[1]) if all(f.is_file() for f in paths) else None
    summary=dict(job=run.name,protocol_sha256=sha256(STUDY/'protocol.json'),workers=workers,worker_drift=cross,
                 completed=len(primary),skips=skip,planned=4,prompts=1,seeds=1,by_layout=by_layout,comparisons=primary,
                 observed_branch_steps=len(steps),validated_trajectories=len(endpoints))
    out.mkdir()
    write_json(out/'summary.json',summary)
    table(out/'steps.csv',steps); table(out/'endpoints.csv',endpoints); table(out/'first_step_rows.csv',positions)
    plot_cells(out,primary)
    lines=['# Moving a conditional through canvas and self-conditioning','',
           f"Job {run.name}. {len(primary)}/4 validated comparisons and {len(skip)} eligibility skips on one prompt and seed.",'',
           'First native follow-up at completed step 4. Cells show conditional tokens at their target out of 12.','',
           '| Worker | Layout | Neither | Canvas only | SC only | Both | SC-only full region | Joint full region |',
           '|---:|---|---:|---:|---:|---:|---|---|']
    for c in primary:
        a=c['cells']
        lines.append('| '+' | '.join(map(str,[c['worker'],c['layout'],*[a[k]['conditional'] for k in CELLS],
                                    a['sc_only']['exact_region'],a['both']['exact_region']]))+' |')
    for name,group in by_layout.items():
        lines.extend(['',f"{name.replace('_',' ').capitalize()} had {group['workers']} eligible workers. "
                      f"Moving SC alone recovered the full rearrangement beyond the unchanged branch in "
                      f"{group['sc_sufficient']}. Adding SC to the canvas move recovered it beyond canvas alone in "
                      f"{group['sc_adds_to_canvas']}. The joint edit was uniquely successful in {group['joint_only']}."])
    if primary:
        lines+=['','[First-step token counts for all four cells](first-step-cells.png)']
    lines+=['','The native-left comparison moves the conditional and its initializer across an independent assignment. '
            'The rightward comparison moves the conditional alone on a shared, prepared canvas. '
            'The layouts test different geometric interventions. Counts of repeats and steps do not add prompts. '
            'The endpoint table gives isolated fixture tests and final text only when the branch reached a terminal state.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return summary
