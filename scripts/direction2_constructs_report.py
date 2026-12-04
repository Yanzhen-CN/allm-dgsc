"""Verify saved native construct runs and compare each perturbation with its own control."""
import argparse
import csv
from functools import lru_cache
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from exp_code.positional_intervention.analyze import read_json, write_json, require, sha256
from exp_code.baselines.scoring import extract_code, score_mbpp
from scripts.direction2_constructs_ops import (block_readout, ast_readout, allowed_for_fixture,edited_canvas,
                                               function_text, bindings)


def arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def event_digest(events):
    h=hashlib.sha256()
    for i in range(len(events['step'])):
        for k,v in sorted(events.items()):
            a=np.asarray(v[i])
            h.update(k.encode())
            h.update(str((a.shape,a.dtype)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def table(path, rows):
    if rows:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


@lru_cache(None)
def functional(source, tests):
    if source is None:
        return 'no complete target function'
    if not allowed_for_fixture(source) or extract_code(source)!=source.strip():
        return 'outside AST allowlist'
    return score_mbpp(source,list(tests))['status']


def truncated_canvas(ids,end_tokens):
    values=np.asarray(ids).copy()
    stop=np.flatnonzero(np.isin(values,end_tokens))
    if len(stop):
        values[stop[0]+1:]=0
    return values


def native_checks(worker,end_tokens):
    model=read_json(worker/'loading/loading.json')
    require(model['status']=='passed' and model['load_attempts']==1 and model['default_backend']=='gpu'
            and model['parameter_dtypes']==['bfloat16'],'Invalid model provenance')
    require(read_json(worker/'gsm_gate/checkpoint_gate.json')['passed'],'GSM gate failed')
    for name in ('original_mbpp_gate','custom_gate'):
        gate=worker/name
        report=read_json(gate/'gate.json')
        require(report['status']=='passed' and all(report['checks'].values()),'Native parity gate failed')
        require(read_json(gate/'prefill_1_full_identity.json')==read_json(gate/'prefill_2_full_identity.json'),
                'Saved prefills differ')
        ns,ds=arrays(gate/'native_events.npz'),arrays(gate/'debugger_events.npz')
        require(ns.keys()==ds.keys()-{'position_offsets'} and all(np.array_equal(v,ds[k]) for k,v in ns.items()),
                'Raw native/debugger outputs differ')
        tok=np.load(gate/'native_tokens.npy')
        require(np.array_equal(tok,np.load(gate/'traced_native_tokens.npy')) and
                np.array_equal(tok[:,:256],np.load(gate/'debugger_tokens.npy')),'Native token check differs')
        restored=np.stack([truncated_canvas(native_case(ns,m,256)['native_last_canvas'],end_tokens) for m in range(len(tok))])
        require(np.array_equal(restored,tok[:,:256]),'Endpoint stop-token truncation differs from native sampler')
        if name=='original_mbpp_gate':
            require(np.array_equal(np.load(worker/'loading/native_tokens.npy'),tok),'Smoke and original native gate differ')
    require(read_json(worker/'third_breakpoint.json')==read_json(worker/'custom_gate/prefill_1_full_identity.json'),
            'Third breakpoint differs')
    return dict(gpus=model['gpus'],parameter_dtype=model['parameter_dtypes'],load_attempts=model['load_attempts'],
                native_sha256=sha256(worker/'custom_gate/native_events.npz'),
                native_tokens_sha256=sha256(worker/'custom_gate/native_tokens.npy'),
                checkpoint_sha256=model['checkpoint_identity_file_sha256'],
                environment={k:model['environment']['dependencies'].get(k) for k in ('jax','jaxlib')},
                flags=model['environment']['flags'],custom_gate_checks=report['checks'])


def verified_unit(path, unit, plan):
    spec=plan[unit['kind']]
    require(list(unit['branches'])==spec['branches'] and unit['checks']['restored_native']
            and unit['checks']['restored_common_base'],'Incomplete branch set or restoration')
    records={}
    m=unit['member']
    for arm,entry in unit['branches'].items():
        dest=path/arm
        branch=read_json(dest/'branch.json')
        require(entry==branch and all(sha256(dest/name)==h for name,h in branch['files'].items()),
                'Raw branch output checksum mismatch: '+str(dest))
        events=arrays(dest/'events.npz')
        require(event_digest(events)==branch['event_digest'],'Saved event digest mismatch')
        observed=read_json(dest/'observations.json')
        edit=read_json(dest/'edit.json')
        end=branch['completed_step']
        start=unit['breakpoint']
        require(start<end<=start+plan['horizon'] and
                list(range(start+1,end+1))==[o['step'] for o in observed] and
                len(observed)==branch['observed'] and len(events['step'])==end and
                np.array_equal(edit['after']['canvas'],events['before'][start,m]),'Incorrect observation horizon or intervention')
        for o in observed:
            i=o['step']-1
            require(np.array_equal(o['canvas'],events['after'][i,m]) and events['active'][i,m] and
                    bool(events['stop'][i,m])==o['focus_done'],'Saved focus canvas or stop differs from event')
        require(observed[-1]['focus_done']==branch['focus_stopped'] and
                (branch['stop_reason']!='horizon' or len(observed)==plan['horizon']),'Incorrect focus stop')
        records[arm]=dict(meta=branch,obs=observed,edit=edit,events=events)
    control,sham=spec['branches'][:2]
    same=lambda a,b:(records[a]['meta']['files']['full_state.json']==records[b]['meta']['files']['full_state.json']
                       and records[a]['meta']['event_digest']==records[b]['meta']['event_digest'])
    if unit['kind']=='sequence':
        require(same(control,sham),'Canvas copy sham differs in state or trace')
        require(same('block_and_declaration','repeat_combined'),'Combined repeat differs')
    else:
        require(same('toward_alternative','repeat_alternative'),'Binding repeat differs')
        a,b=records[control],records[sham]
        require(all(np.array_equal(a['events'][k][:,m],b['events'][k][:,m])
                    for k in ('sampled','after','accepted','stop','active')) and
                max(abs(v-w) for k in ('original','alternative') for v,w in
                    zip(a['obs'][0]['probabilities'][k][1:],b['obs'][0]['probabilities'][k][1:],strict=True))
                    <=spec['sham_watch_tolerance'],'Physical sham effect exceeds limit')
    return records


def native_case(events,member,width):
    stop=next((i for i in range(len(events['step'])) if events['active'][i,member] and events['stop'][i,member]),None)
    return dict(native_focus_stop=None if stop is None else stop+1,native_end_step=len(events['step']) if stop is None else stop+1,
                native_end_reason='step_cap' if stop is None else 'adaptive',
                native_last_canvas=events['after'][len(events['step'])-1 if stop is None else stop,member,:width])


def unit_analysis(worker,folder,unit,plan,native,tokenizer,end_tokens=()):
    records=verified_unit(folder,unit,plan)
    kind=unit['kind']
    member=unit['member']
    case=plan['cases'][member]['id']
    study_type=unit['preparation']
    meta=dict(worker=worker,case=case,study=study_type,unit=folder.name,breakpoint=unit['breakpoint'])
    base=records[plan[kind]['branches'][0]]
    ctx=native_case(native,member,256)
    native_ids=ctx.pop('native_last_canvas')
    native_emitted=truncated_canvas(native_ids,end_tokens)
    for record in records.values():
        for k,v in native.items():
            n=unit['breakpoint']
            require(np.array_equal(record['events'][k][:n],v[:n]),'Branch introduced a change before the intervention')
    if study_type=='unmodified_native':
        end=base['meta']['completed_step']
        require(all(np.array_equal(base['events'][k],v[:end]) for k,v in native.items()),'Organic baseline differs from native trace')
    select=None
    if kind=='sequence':
        preparation=read_json(folder/'geometry.json')
        geo=preparation['geometry']
        ctx['common_prefix_changed_rows']=preparation['native_prefix_rows_changed']
        audited=range(geo['start'],geo['start']+geo['width']+geo['length'])
        fx=next(f for f in plan['sequence']['fixtures'] if f['name']==case)
        if study_type=='native_suffix_reservation':
            fx=dict(fx,block=tokenizer.decode(geo['block']))
        native_function=ast_readout(tokenizer.decode(truncated_canvas(native_ids,end_tokens).tolist()),fx,plan['sequence'])
        ctx.update(native_ast_block=native_function['block'],native_ast_order=native_function['declaration_immediately_before'],
                   native_function_tests=functional(native_function['source'],tuple(fx['tests'])))
    else:
        select=read_json(folder/'binding.json')
        site=select['site']
        audited=[site['binder']]
    mask=np.ones(256,bool)
    mask[list(audited)]=False
    steps=[]
    arms=[]
    for arm,record in records.items():
        obs,events,branch=record['obs'],record['events'],record['meta']
        start=unit['breakpoint']
        before,after=record['edit']['before'],record['edit']['after']
        require(before==base['edit']['before'],'Arms do not share the same immediate baseline')
        if kind=='sequence':
            require(np.array_equal(edited_canvas(before['canvas'],geo,arm),after['canvas']) and
                    before['expected_token_probabilities']==after['expected_token_probabilities'],
                    'Immediate block patch or preservation of SC differs')
        else:
            require(before['canvas']==after['canvas'] and
                    all(before['probabilities'][k][1:]==after['probabilities'][k][1:] for k in ('original','alternative')),
                    'Immediate binding patch changed the canvas or another watched row')
            if arm!='baseline':
                key='toward_alternative' if arm=='repeat_alternative' else arm
                applied=select['dose']['measured'][key]
                require(max(abs(after['probabilities'][k][0]-applied[k+'_after']) for k in ('original','alternative'))<1e-8,
                        'Dose report differs from immediate stored probability')
        for j,o in enumerate(obs):
            t=o['step']-1
            ref=base['obs'][j] if j<len(base['obs']) else None
            row=dict(**meta,arm=arm,step=o['step'],followup=j+1,focus_stopped=o['focus_done'],baseline_observed=bool(ref))
            if ref:
                for field in ('sampled','accepted','after'):
                    delta=base['events'][field][t,member]!=events[field][t,member]
                    row[field+'_changed']=int(delta.sum())
                    row[field+'_outside']=int(delta[mask].sum())
                row['accepted_to_renoised']=int((base['events']['accepted'][t,member]&~events['accepted'][t,member]).sum())
                row['renoised_to_accepted']=int((~base['events']['accepted'][t,member]&events['accepted'][t,member]).sum())
            if kind=='sequence':
                geom=block_readout(events['after'][t,member],geo)
                require(geom==o['tokens'],'Saved block metrics differ from raw emitted canvas')
                sampled=block_readout(events['sampled'][t,member],geo)
                row.update(**geom,sampled_destination_correct=sampled['destination_correct'],
                           sampled_joint_exact=sampled['joint_exact'],ast_block=o['function']['block'],
                           ast_order=o['function']['declaration_immediately_before'])
                for key,ps in o['expected_token_probabilities'].items():
                    require(np.isfinite(ps).all() and all(0<=p<=1 for p in ps),'Invalid full-vocabulary probabilities')
                    row['mean_'+key+'_p']=float(np.mean(ps))
                    if ref:
                        row['delta_mean_'+key+'_p']=row['mean_'+key+'_p']-float(np.mean(ref['expected_token_probabilities'][key]))
            else:
                score=o['probabilities']
                for k in ('original','alternative','balance'):
                    for label,val in zip(('binder','use1','use2','mirror1','mirror2'),score[k],strict=True):
                        row[k+'_'+label]=val
                if ref:
                    delta=np.array(score['balance'])-np.array(ref['probabilities']['balance'])
                    local=delta[1:3]-delta[3:]
                    row.update(use1_minus_mirror=float(local[0]),use2_minus_mirror=float(local[1]),
                               role_contrast=float(local.mean()))
            steps.append(row)
        last=obs[-1]
        reference=base['obs'][-1]
        stopped=branch['stop_reason'] in ('adaptive','step_cap')
        control_stopped=base['meta']['stop_reason'] in ('adaptive','step_cap')
        final_ids=np.array(last['canvas'])
        endpoint=dict(**meta,arm=arm,observed=len(obs),last_step=last['step'],stop=branch['stop_reason'],
                      paired_final=stopped and control_stopped,**ctx)
        if stopped and control_stopped:
            d=final_ids!=reference['canvas']
            trim=truncated_canvas(final_ids,end_tokens)
            base_trim=truncated_canvas(reference['canvas'],end_tokens)
            endpoint.update(final_token_changes=int(d.sum()),final_outside_changes=int(d[mask].sum()),
                            final_raw_text_equal=last['text']==reference['text'],
                            final_emitted_token_changes=int((trim!=base_trim).sum()),
                            final_text_equal=tokenizer.decode(trim.tolist())==tokenizer.decode(base_trim.tolist()))
        emitted=tokenizer.decode(truncated_canvas(final_ids,end_tokens).tolist()) if stopped else None
        endpoint['emitted_text']=emitted
        if stopped:
            endpoint['final_emitted_token_changes_vs_native']=int(np.count_nonzero(truncated_canvas(final_ids,end_tokens)!=native_emitted))
            endpoint['final_emitted_text_equal_native']=emitted==tokenizer.decode(native_emitted.tolist())
        if kind=='sequence':
            imposed=record['edit']['after']['tokens']
            require(imposed==block_readout(record['edit']['after']['canvas'],geo),'Immediate imposed geometry differs')
            if arm in ('block_and_declaration','repeat_combined'):
                require(imposed['joint_exact'] and record['edit']['after']['function']['declaration_immediately_before'],
                        'The intervention failed to impose a complete, syntactically valid move')
            returned_ast=ast_readout(emitted,fx,plan['sequence']) if stopped else None
            endpoint.update(imposed_joint=imposed['joint_exact'],first_joint=obs[0]['tokens']['joint_exact'],
                            last_joint=last['tokens']['joint_exact'],last_ast_order=last['function']['declaration_immediately_before'],
                            last_ast_conditional=last['function']['block'],last_parse=last['function']['parsed'],
                            emitted_ast_order=returned_ast['declaration_immediately_before'] if stopped else None,
                            emitted_ast_conditional=returned_ast['block'] if stopped else None,
                            fixture_tests=functional(returned_ast['source'],tuple(fx['tests'])) if stopped else 'horizon censored')
        else:
            fn,_=function_text(emitted if stopped else last['text'],site['function'])
            families=select['families']
            labels=lambda p:('original' if final_ids[p] in families[0] else 'alternative' if final_ids[p] in families[1] else 'other')
            endpoint.update(last_binder=labels(site['binder']),last_use1=labels(site['uses'][0]),last_use2=labels(site['uses'][1]),
                            parsed_function=fn is not None,last_AST_bindings=[n for n,b,u in bindings(fn)[0]] if fn is not None else [])
        arms.append(endpoint)
    return dict(**meta,status='complete',checks=unit['checks'],roles=select,arms=arms,steps=steps)



def late_function_score(text,tests):
    import ast
    fn,source=function_text(text,'check_value')
    if fn is None:return 'no complete target function'
    if allowed_for_fixture(source):return functional(source,tuple(tests))
    allowed=(ast.FunctionDef,ast.arguments,ast.arg,ast.Expr,ast.Constant,ast.Return,ast.Assign,ast.For,
             ast.If,ast.Compare,ast.Eq,ast.NotEq,ast.Gt,ast.Lt,ast.GtE,ast.LtE,ast.Name,ast.Load,ast.Store,
             ast.UnaryOp,ast.Not,ast.USub,ast.UAdd,ast.Call,ast.Attribute,ast.BoolOp,ast.And,ast.Or,ast.Pass)
    args=fn.args.args
    nodes=list(ast.walk(fn))
    if (not args or fn.decorator_list or fn.args.defaults or fn.args.kw_defaults or any(a.annotation for a in args)
            or fn.returns or len(nodes)>300 or extract_code(source)!=source.strip()
            or sum(isinstance(n,ast.FunctionDef) for n in nodes)!=1):
        return 'outside AST allowlist'
    for n in nodes:
        if not isinstance(n,allowed) or isinstance(n,ast.Name) and n.id.startswith('__'):
            return 'outside AST allowlist'
        if isinstance(n,ast.Assign) and not all(isinstance(t,ast.Name) for t in n.targets):
            return 'outside AST allowlist'
        if isinstance(n,ast.Attribute) and not (isinstance(n.ctx,ast.Load) and n.attr=='values'
                and isinstance(n.value,ast.Name) and n.value.id==args[0].arg):
            return 'outside AST allowlist'
        if isinstance(n,ast.Call) and not (isinstance(n.func,ast.Attribute) and not n.args and not n.keywords):
            return 'outside AST allowlist'
    return score_mbpp(source,tests)['status']


def late_analysis(i,w,study,plan,tokenizer,end_tokens):
    result=read_json(w/'late_mbpp/late.json')
    if result['status']!='complete':
        return None,dict(worker=i,unit='late_native_mbpp464',status=result['status'],
                         selected_step=result['selected_step'])
    spec=read_json(study/'late_design.json')
    root=Path(__file__).resolve().parents[1]
    original=read_json(root/'configs/debugger_run.json')['plans']['mbpp']['cases'][:4]
    m=spec['focus']
    require(original[m]['id']==spec['case'] and not original[m]['test_imports'],'Foreign MBPP464 scoring input')
    fixture=dict(name=spec['function'],block=spec['condition'],tests=original[m]['tests'])
    cfg=dict(plan,cases=[{'id':spec['function'] if j==m else c['id']} for j,c in enumerate(original)],
             sequence=dict(plan['sequence'],fixtures=[fixture]))
    folder=w/'late_mbpp/sequence_check_value'
    unit=read_json(folder/'unit.json')
    native=arrays(w/'original_mbpp_gate/native_events.npz')
    require(sha256(w/'original_mbpp_gate/native_events.npz')==result['native_events_sha256'] and
            result['selected_step']==unit['breakpoint'] and result['branch_count']==7,'Late branch identity changed')
    audited=unit_analysis(i,folder,unit,cfg,native,tokenizer,end_tokens)
    base_ids=truncated_canvas(native_case(native,m,256)['native_last_canvas'],end_tokens)
    readout=read_json(study/'late_path_readout.json')
    require(readout['case']==spec['case'],'Foreign late functional readout')
    for row in audited['arms']:
        row['native_function_tests']=late_function_score(tokenizer.decode(base_ids.tolist()),fixture['tests'])
        if row['emitted_text'] is not None:
            row['fixture_tests']=late_function_score(row['emitted_text'],fixture['tests'])
            row.update({name:late_function_score(row['emitted_text'],(test,)) for name,test in readout['tests'].items()})
    audited['additional_readout_sha256']=sha256(study/'late_path_readout.json')
    for row in [audited,*audited['arms'],*audited['steps']]:
        row.update(study='late_native_mbpp464',case=spec['case'],unit='late_native_mbpp464')
    return audited,None


def make_plots(dest,steps):
    from matplotlib.ticker import MaxNLocator
    colors={'block_and_declaration':'#096861','block_only':'#776a15','declaration_only':'#ae6525',
            'keyword_and_declaration':'#a24073','scaffold':'#505969'}
    relevant=[r for r in steps if r['study'] in ('fixed_scaffold','native_suffix_reservation','late_native_mbpp464') and r['arm'] in colors]
    keys=sorted({(r['worker'],r['study'],r['case']) for r in relevant})
    if keys:
        fig,axes=plt.subplots(len(keys),2,squeeze=False,figsize=(10,2.25*len(keys)+.8),layout='constrained')
        for (w,s,c),ax in zip(keys,axes,strict=True):
            for arm,color in colors.items():
                rows=[r for r in relevant if (r['worker'],r['study'],r['case'],r['arm'])==(w,s,c,arm)]
                xx=[r['step'] for r in rows]
                for a,yy in zip(ax,[[r['destination_correct']/r['block_tokens'] for r in rows],
                                   [r['mean_destination_p'] for r in rows]],strict=True):
                    a.plot(xx,yy,'.-',color=color,label=arm.replace('_',' '),lw=1.6,ms=5)
            ax[0].set_ylabel(f"Process {w} · {c}\n"+('fixed block' if s=='fixed_scaffold' else 'native block'))
            for a in ax:
                a.grid(alpha=.18); a.set_ylim(-.03,1.03);a.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0,0].set_title('Emitted target block · fraction of exact tokens')
        axes[0,1].set_title('Mean probability of the intended target tokens')
        for a in axes[-1]: a.set_xlabel('Completed native step')
        axes[0,1].legend(fontsize=7,loc='best')
        fig.savefig(dest/'conditional_trajectories.png',dpi=160);plt.close(fig)
    roles=[r for r in steps if 'role_contrast' in r and r['arm'] in ('toward_alternative','toward_original')]
    keys=sorted({(r['worker'],r['study'],r['case']) for r in roles})
    if keys:
        fig,axes=plt.subplots(len(keys),1,squeeze=False,figsize=(8,2.1*len(keys)+.8),layout='constrained')
        for (w,s,c),(ax,) in zip(keys,axes,strict=True):
            for arm,color in [('toward_alternative','#096861'),('toward_original','#a24073')]:
                rows=[r for r in roles if (r['worker'],r['study'],r['case'],r['arm'])==(w,s,c,arm)]
                ax.plot([r['step'] for r in rows],[r['role_contrast'] for r in rows],'.-',label=arm.replace('_',' '),color=color)
            ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.18);ax.set_ylabel(f'Process {w} · {c}');ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0,0].set_title('Change in alternative-minus-original probability at uses minus mirrors')
        axes[0,0].legend(fontsize=8);axes[-1,0].set_xlabel('Completed native step')
        fig.savefig(dest/'binding_trajectories.png',dpi=160);plt.close(fig)



def decisions(units,steps):
    result={}
    for name in ('fixed_scaffold','native_suffix_reservation','late_native_mbpp464','unmodified_native','balanced_binding'):
        group=[u for u in units if u['study']==name]
        instances=[]
        for u in group:
            lead={r['arm']:r for r in steps if r['worker']==u['worker'] and r['unit']==u['unit'] and r['followup']==1}
            arms={a['arm']:a for a in u['arms']}
            if name in ('fixed_scaffold','native_suffix_reservation','late_native_mbpp464'):
                comb=lead['block_and_declaration']
                full=arms['block_and_declaration']
                ok=comb['joint_exact'] and not lead['scaffold']['joint_exact'] and not lead['keyword_and_declaration']['joint_exact']
                d=dict(next_joint=comb['joint_exact'],first_whole_tokens=comb['destination_correct'],
                       first_keyword_tokens=lead['keyword_and_declaration']['destination_correct'],block_tokens=comb['block_tokens'],
                       next_joint_scaffold=lead['scaffold']['joint_exact'],next_joint_keyword=lead['keyword_and_declaration']['joint_exact'],
                       last_joint=full['last_joint'],native_stop_joint=full['last_joint'] if full['stop']!='horizon' else None,
                       final_ast_order=full['emitted_ast_order'],
                       end_step=full['last_step'],stop=full['stop'],case_criterion=ok)
            else:
                fw,bw=lead['toward_alternative'],lead['toward_original']
                ok=fw['role_contrast']>0 and bw['role_contrast']<0
                d=dict(toward_alternative=fw['role_contrast'],toward_original=bw['role_contrast'],
                       forward_individual=[fw['use1_minus_mirror'],fw['use2_minus_mirror']],
                       reverse_individual=[bw['use1_minus_mirror'],bw['use2_minus_mirror']],case_criterion=ok,
                       both_sites_correct=all(fw[k]>0 and bw[k]<0 for k in ('use1_minus_mirror','use2_minus_mirror')))
            instances.append(dict(worker=u['worker'],case=u['case'],**d))
        expected=2 if name in ('native_suffix_reservation','late_native_mbpp464') else 4
        n=sum(x['case_criterion'] for x in instances)
        cases={x['case'] for x in instances}
        paired=len({(x['case'],x['worker']) for x in instances})==expected and len(cases)==expected//2
        result[name]=dict(measured=len(instances),distinct_prompts=len(cases),target_units=expected,
                          criterion_met=n,across_both_processes_and_planned_cases=(n==expected if paired else None),
                          instances=instances)
    return result


def compare_processes(run,workers,plan):
    if not all(workers.get(str(i),{}).get('verified') for i in (1,2)):
        return None
    a,b=[run/f'worker_{i}' for i in (1,2)]
    require(read_json(a/'cases.json')==read_json(b/'cases.json'),'Fresh-process prompt or batch identity differs')
    v1,v2=(workers[str(i)]['verified'] for i in (1,2))
    require(v1['checkpoint_sha256']==v2['checkpoint_sha256'] and
            {g['uuid'] for g in v1['gpus']}=={g['uuid'] for g in v2['gpus']},
            'Different checkpoint or assigned GPU identities across planned repeats')
    x,y=[arrays(w/'custom_gate/native_events.npz') for w in (a,b)]
    cases=[]
    for m,c in enumerate(plan['cases']):
        p,q=(native_case(events,m,256) for events in (x,y))
        cases.append(dict(case=c['id'],native_stops=[p['native_focus_stop'],q['native_focus_stop']],
                          terminal_token_changes=int((p['native_last_canvas']!=q['native_last_canvas']).sum()),
                          **{'step2_'+k+'_changes':int((x[k][1,m]!=y[k][1,m]).sum()) for k in ('sampled','accepted','after')}))
    return dict(full_breakpoint_identity_equal=read_json(a/'third_breakpoint.json')==read_json(b/'third_breakpoint.json'),
                native_tokens_equal=v1['native_tokens_sha256']==v2['native_tokens_sha256'],cases=cases)


def analyze(study,run,out):
    import sentencepiece as spm
    from gemma.gm.text._tokenizer import Gemma4Tokenizer
    special=Gemma4Tokenizer.special_tokens
    end_tokens=(int(special.EOS),int(special.END_OF_TURN),int(special.BEGIN_OF_TOOL_RESPONSE))
    root=Path(__file__).resolve().parents[1]
    plan=read_json(study/'design.json')
    freeze=read_json(study/'collection_freeze.json')
    require(freeze['tests_passed'] and freeze['design_sha256']==sha256(study/'design.json') and
            all(sha256(study/'collection_source'/p)==h for p,h in freeze['sources'].items()),
            'Collection freeze does not match saved source')
    tokenizer=spm.SentencePieceProcessor(model_file=str(Path(read_json(root/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
    out.mkdir(parents=True,exist_ok=False)
    units=[];screens={};workers={};pending=[]
    for i in (1,2):
        w=run/f'worker_{i}'
        if not (w/'worker.json').exists():
            workers[str(i)]={'status':'unstarted'};continue
        state=read_json(w/'worker.json')
        workers[str(i)]=dict(status=state['status'],gates=state['gates'],error=state.get('error'))
        if not (w/'third_breakpoint.json').exists():
            continue
        require(state['collection_freeze_sha256']==sha256(study/'collection_freeze.json'),'Worker collection identity mismatch')
        workers[str(i)]['verified']=native_checks(w,end_tokens)
        screens[str(i)]=dict(identifiers=read_json(w/'selection.json'),natural_sequence=read_json(w/'natural_selection.json'))
        native=arrays(w/'custom_gate/native_events.npz')
        for path in sorted(w.glob('*/unit.json')):
            unit=read_json(path)
            if unit['status']!='complete':
                pending.append(dict(worker=i,unit=path.parent.name,status=unit['status'],branches=list(unit['branches'])))
                continue
            units.append(unit_analysis(i,path.parent,unit,plan,native,tokenizer,end_tokens))
        for key,v in state['units'].items():
            if v['status']=='skipped_stopped':
                pending.append(dict(worker=i,unit=key,**v))
        if (w/'late_mbpp/late.json').exists():
            screens[str(i)]['late_original_mbpp']=read_json(w/'late_mbpp/late.json')
            extra,other=late_analysis(i,w,study,plan,tokenizer,end_tokens)
            if extra is not None:units.append(extra)
            if other is not None:pending.append(other)
    steps=[r for u in units for r in u.pop('steps')]
    arms=[r for u in units for r in u['arms']]
    table(out/'steps.csv',steps);table(out/'endpoints.csv',arms)
    write_json(out/'selection.json',screens)
    write_json(out/'summary.json',dict(job=run.name,workers=workers,complete=units,other_units=pending,
                                       decisions=decisions(units,steps),fresh_process_comparison=compare_processes(run,workers,plan),
                                       sources=freeze['sources'],analysis_sha256=sha256(__file__),design_sha256=freeze['design_sha256']))
    make_plots(out,steps)
    return workers,units,steps


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('study','run','out'):
        cli.add_argument('--'+key,required=True,type=Path)
    args=cli.parse_args()
    ws,us,ss=analyze(args.study,args.run,args.out)
    print('Verified',len(us),'complete units;',len(ss),'observed branch steps;', {w:s['status'] for w,s in ws.items()})
