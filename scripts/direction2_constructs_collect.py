"""Collect paired interventions from restored native breakpoints on one resident model."""
import dataclasses
import gc
import numpy as np
import jax
import jax.numpy as jnp
import sentencepiece as spm

from exp_code.common.probability import replace_row
from exp_code.positional_intervention.analyze import read_json, write_json, sha256, require
from exp_code.positional_intervention.batch_gates import breakpoint_identity, save_events
from exp_code.positional_intervention.memory_audit import state_signature, release_engine
from exp_code.positional_intervention.run_batch import TimeLimit
from exp_code.positional_intervention.position_math import probabilities
from exp_code.positional_intervention.resident_position import _event_digest
from exp_code.semantic_intervention.debug_console import prepare_canvas
from scripts.direction2_constructs_ops import (geometry, edited_canvas, block_readout, ast_readout,
    centered_rows, select_sites, names_in_scope, prepared_binding, balanced_reference, select_natural)


def native_prefix(engine, native):
    for i, event in enumerate(engine.recorder.events):
        for key in native:
            require(key in event and np.array_equal(event[key],native[key][i]),
                    f'Native prefix mismatch at completed step {i+1} field {key}')


def set_canvas(engine, member, target, positions):
    state=engine.state
    indices=np.asarray(positions,dtype=np.int32)
    engine._editable(member,int(indices[0]))
    original=np.asarray(state.canvas)
    expected=original.copy()
    expected[member,indices]=target[indices]
    canvas=state.canvas.at[member,indices].set(jnp.asarray(target[indices],dtype=state.canvas.dtype))
    engine.state=dataclasses.replace(state,canvas=canvas)
    require(np.array_equal(np.asarray(canvas),expected),'Canvas intervention escaped the intended write mask')
    require(all(getattr(engine.state,k) is getattr(state,k) for k in ('sc_embeddings','sc_logits','rng','done')),
            'Canvas intervention changed SC, RNG or stopping')


def set_binding(engine, member, pos, row):
    state=engine.state
    engine._editable(member,pos)
    if not hasattr(engine,'_position_encode'):
        model=engine.sampler.model
        dtype=state.sc_embeddings.dtype
        def encode(params, values):
            result=model.apply({'params':params},values,method=lambda module,x:module.embedder.encode_logits(x))
            return result.astype(dtype)
        engine._position_encode=jax.jit(encode)
    values=jnp.asarray(row,dtype=state.sc_logits.dtype)[None,None,:]
    embedding=engine._position_encode(engine.params,values)[0,0]
    new_logits=replace_row(state.sc_logits, member, pos, values[0,0])
    new_embedding=state.sc_embeddings.at[member,pos].set(embedding)
    jax.block_until_ready(new_embedding)
    engine.state=dataclasses.replace(state,sc_logits=new_logits,sc_embeddings=new_embedding)
    require(np.array_equal(np.asarray(new_logits[member,pos],dtype=np.float32),np.asarray(row,dtype=np.float32)),
            'Stored binding logits differ from the requested BF16 row')
    require(all(getattr(engine.state,k) is getattr(state,k) for k in ('canvas','rng','done')),
            'Binding edit changed canvas, RNG or stopping')
    # Hash matrix-sized slices on host rather than materialize multiple full GPU states.
    for field in ('sc_logits','sc_embeddings'):
        a,b=getattr(state,field),getattr(engine.state,field)
        for m in range(a.shape[0]):
            chunks=[(0,pos),(pos+1,a.shape[1])] if m==member else [(0,a.shape[1])]
            for start,end in chunks:
                for start_chunk in range(start,end,16):
                    sl=slice(start_chunk,min(end,start_chunk+16))
                    require(np.array_equal(np.asarray(a[m,sl]),np.asarray(b[m,sl])),
                            'Binding edit changed another row of '+field)


def role_readout(engine, member, site, old_ids, alt_ids):
    positions=[site['binder'],*site['uses'],*site['mirrors']]
    rows=np.asarray(engine.state.sc_logits[member,np.asarray(positions)],dtype=np.float32)
    p=probabilities(rows)
    a=p[:,old_ids].sum(axis=1)
    b=p[:,alt_ids].sum(axis=1)
    return dict(positions=positions,original=a.tolist(),alternative=b.tolist(),balance=(b-a).tolist())


def block_probabilities(engine,member,geo):
    start,n,k=geo['start'],geo['length'],geo['width']
    rows=np.asarray(engine.state.sc_logits[member,start:start+n+k],dtype=np.float32)
    # Accumulate only the required token probabilities. Keep full-vocabulary host normalization bounded.
    looks=[('source',0,geo['block']),('destination',k,geo['block']),('declaration',0,geo['filler'])]
    result={a:[] for a,_,_ in looks}
    for i in range(0,len(rows),4):
        p=probabilities(rows[i:i+4])
        for label,offset,tokens in looks:
            for j in range(max(i,offset),min(i+len(p),offset+len(tokens))):
                result[label].append(float(p[j-i,tokens[j-offset]]))
    return result


def watch(engine, member, tokenizer, kind, context):
    ids=np.asarray(engine.state.canvas[member]).tolist()
    text=tokenizer.decode(ids)
    row=dict(step=engine.state.step,canvas=ids,text=text,focus_done=bool(engine.state.done[member]))
    if kind=='sequence':
        row.update(tokens=block_readout(ids,context['geo']),function=ast_readout(text,context['fixture'],context['spec']),
                   expected_token_probabilities=block_probabilities(engine,member,context['geo']))
    else:
        row['probabilities']=role_readout(engine,member,context['site'],*context['families'])
    return row


def run_unit(engine, member, folder, plan, kind, context, native, tokenizer, saveprogress, guard, memory):
    try:
        return _run_unit(engine,member,folder,plan,kind,context,native,tokenizer,saveprogress,guard,memory)
    except BaseException as exc:
        if 'unit_native' in engine.snapshots:
            engine.restore('unit_native')
            engine.snapshots.pop('unit_base',None)
            del engine.snapshots['unit_native']
        path=folder/'unit.json'
        if path.is_file():
            report=read_json(path)
            report.update(status='partial_walltime' if isinstance(exc,TimeLimit) else 'failed',error=repr(exc))
            write_json(path,report)
        raise


def _run_unit(engine, member, folder, plan, kind, context, native, tokenizer, saveprogress, guard, memory):
    """All conditions share the exact saved state, including the original schedule and PRNG."""
    spec=plan[kind]
    folder.mkdir()
    branches=spec['branches']
    preparation=context.get('preparation','fixed_scaffold' if kind=='sequence' else 'unmodified_native')
    report=dict(status='running',kind=kind,preparation=preparation,member=member,breakpoint=engine.state.step,branches={},checks={})
    write_json(folder/'unit.json',report)
    original=engine.state
    cache=engine.cache
    native_digest=_event_digest(engine.recorder.events)
    engine.save('unit_native')
    if kind=='sequence':
        geo=context['geo']
        clean=np.asarray(engine.state.canvas[member]).copy()
        clean[:len(geo['scaffold'])]=geo['scaffold']
        write_json(folder/'geometry.json',dict(geometry=geo,native_canvas=np.asarray(original.canvas[member]).tolist(),
                                               native_prefix_rows_changed=int(np.count_nonzero(clean[:len(geo['scaffold'])]!=np.asarray(original.canvas[member])[:len(geo['scaffold'])]))))
        set_canvas(engine,member,clean,np.arange(geo.get('common_write_start',0),len(geo['scaffold'])))
    else:
        site=context['site']
        families=context['families']
        if preparation=='balanced_binding':
            prefix=context['scaffold']
            common=np.asarray(engine.state.canvas[member]).copy()
            common[:len(prefix)]=prefix
            set_canvas(engine,member,common,np.arange(len(prefix)))
            raw=np.asarray(engine.state.sc_logits[member,site['binder']],dtype=np.float32)
            ref=balanced_reference(raw,families,context['reference_family_mass'])
            set_binding(engine,member,site['binder'],ref)
            np.savez_compressed(folder/'binding_reference.npz',native_row=raw,common_row=ref.astype(np.float32),
                                native_canvas=np.asarray(original.canvas[member]),common_canvas=common)
        rows,dose=centered_rows(np.asarray(engine.state.sc_logits[member,site['binder']],dtype=np.float32),
                                *families,spec)
        write_json(folder/'binding.json',dict(site=site,families=families,dose=dose))
    engine.save('unit_base')
    base=engine.state
    base_trace=_event_digest(engine.recorder.events)
    start=base.step
    try:
        if kind=='identifier' and not dose['eligible']:
            report.update(status='skipped_dose',reason='Stored symmetric dose or zero-dose tolerance failed')
            return report
        for arm in branches:
            guard(kind+' '+arm,75)
            engine.restore('unit_base')
            path=folder/arm
            path.mkdir()
            memory(kind+'_'+arm+'_restored',engine)
            imposed=watch(engine,member,tokenizer,kind,context)
            if kind=='sequence' and arm!='scaffold':
                target=edited_canvas(np.asarray(base.canvas[member]),geo,arm)
                s,n,k=geo['start'],geo['length'],geo['width']
                set_canvas(engine,member,target,np.arange(s,s+n+k))
            elif kind=='identifier' and arm!='baseline':
                row=rows['toward_alternative' if arm=='repeat_alternative' else arm]
                set_binding(engine,member,site['binder'],row)
            after=watch(engine,member,tokenizer,kind,context)
            observations=[]
            write_json(path/'edit.json',dict(before=imposed,after=after))
            for _ in range(plan['horizon']):
                if engine.finished or bool(engine.state.done[member]):
                    break
                engine.step()
                observations.append(watch(engine,member,tokenizer,kind,context))
            require(bool(observations),'Active breakpoint yielded zero model predictions')
            if preparation=='unmodified_native' and arm=='baseline':
                native_prefix(engine,native)
                report['checks']['baseline_native_events']=True
            save_events(path/'events.npz',engine.recorder.events)
            terminal=state_signature(engine.state)
            write_json(path/'full_state.json',terminal)
            write_json(path/'observations.json',observations)
            stopped=bool(engine.state.done[member])
            reason=('step_cap' if engine.state.step>=engine.sampler.max_denoising_steps else
                    'adaptive' if stopped else 'horizon')
            result=dict(completed_step=engine.state.step,focus_stopped=stopped,stop_reason=reason,
                        observed=len(observations),event_digest=_event_digest(engine.recorder.events),
                        files={name:sha256(path/name) for name in ('full_state.json','events.npz','observations.json','edit.json')})
            write_json(path/'branch.json',result)
            report['branches'][arm]=result
            write_json(folder/'unit.json',report)
            memory(kind+'_'+arm+'_saved',engine)
            saveprogress(kind+'_'+folder.name+'_'+arm)
            if arm in ('self_copy','sham'):
                baseline_name=branches[0]
                baseline=report['branches'][baseline_name]
                same_terminal=baseline['files']['full_state.json']==result['files']['full_state.json']
                same_trace=baseline['event_digest']==result['event_digest']
                report['checks'].update(sham_terminal_full_equal=same_terminal,sham_all_events_equal=same_trace)
                if kind=='sequence':
                    require(same_terminal and same_trace,'Physical canvas self-copy differs')
                else:
                    base_obs=read_json(folder/baseline_name/'observations.json')
                    diff=max(abs(v-w) for k in ('alternative','original') for v,w in
                             zip(observations[0]['probabilities'][k][1:],base_obs[0]['probabilities'][k][1:],strict=True))
                    with np.load(folder/baseline_name/'events.npz') as a, np.load(path/'events.npz') as b:
                        same_discrete=(result['completed_step']==baseline['completed_step'] and
                                       result['focus_stopped']==baseline['focus_stopped'] and
                                       all(np.array_equal(a[key][:,member],b[key][:,member])
                                           for key in ('active','stop','sampled','accepted','after')))
                    passed=same_discrete and diff<=spec['sham_watch_tolerance']
                    report['checks'].update(sham_max_untouched_probability_change=diff,sham_discrete_equal=same_discrete,
                                            sham_qualified=passed)
                    if not passed:
                        report.update(status='sham_sensitive',reason='Physical zero dose changed watched or discrete behavior')
                        return report
        a,b=branches[-2:] if kind=='sequence' else ('toward_alternative','repeat_alternative')
        a,b=report['branches'][a],report['branches'][b]
        require(a['files']['full_state.json']==b['files']['full_state.json'] and a['event_digest']==b['event_digest']
                and a['files']['observations.json']==b['files']['observations.json'],'Repeat differs')
        report['checks']['repeat_full_state_trace_observations_equal']=True
        report['status']='complete'
        return report
    finally:
        engine.restore('unit_base')
        report['checks']['restored_common_base']=engine.state is base and engine.cache is cache and _event_digest(engine.recorder.events)==base_trace
        del engine.snapshots['unit_base']
        engine.restore('unit_native')
        del engine.snapshots['unit_native']
        report['checks']['restored_native']=engine.state is original and engine.cache is cache and _event_digest(engine.recorder.events)==native_digest
        require(report['checks']['restored_native'] and report['checks']['restored_common_base'],'Incomplete restoration')
        write_json(folder/'unit.json',report)


def collect_panel(chat, old, plan, prompts, study, run, folder, index, status, save, guard, memory):
    from pathlib import Path
    tokenizer=spm.SentencePieceProcessor(model_file=str(Path(old['checkpoint'])/'tokenizer.model'))
    gate=folder/'custom_gate'
    final=np.load(gate/'native_tokens.npy')[:,:chat.canvas_length]
    with np.load(gate/'native_events.npz') as npz:
        native={k:npz[k] for k in npz.files}
    previous=None if index==1 else read_json(run/'worker_1/selection.json')['selected']
    selection=select_sites(tokenizer,final,native,plan,previous)
    write_json(folder/'selection.json',selection)
    sequence=plan['sequence']
    units=[('sequence','sequence',member,sequence['step'],dict(geo=geometry(tokenizer,fixture,sequence),fixture=fixture,spec=sequence))
           for member,fixture in zip(sequence['members'],sequence['fixtures'],strict=True)]
    for site in selection['selected']:
        units.append(('identifier','identifier',site['member'],site['step'],dict(site=site,families=[
            names_in_scope(tokenizer,n) for n in (site['name'],site['alternative'])])))
    from exp_code.positional_intervention.run_batch import ROOT
    secondary=read_json(study/'secondary_design.json')
    require(sha256(study/'secondary_design.json')==sha256(ROOT/'configs/direction2_constructs_secondary.json')
            and secondary['parent_design_sha256']==sha256(study/'design.json'),'Changed supplementary design')
    ident_spec=secondary['controlled_identifier']
    for member,fixture in zip(ident_spec['members'],ident_spec['fixtures'],strict=True):
        context=prepared_binding(tokenizer,fixture,member,ident_spec['step'])
        context['reference_family_mass']=ident_spec['reference_family_mass']
        units.append(('controlled_identifier','identifier',member,ident_spec['step'],context))
    prev=None if index==1 else read_json(run/'worker_1/natural_selection.json')['selected']
    screen,choice=select_natural(tokenizer,final,native,plan,secondary['natural_sequence'],prev,index!=1)
    write_json(folder/'natural_selection.json',dict(screen=screen,selected=choice[0] if choice else None))
    if choice:
        sig,ctx=choice
        units.append(('natural_sequence','sequence',sig['member'],sig['step'],ctx))
    save('baseline_selection_frozen')
    guard('third fresh native breakpoint',220)
    engine,initial=prepare_canvas(chat,prompts,plan['seed'])
    try:
        engine.until(2)
        ident=breakpoint_identity(engine,initial)
        write_json(folder/'third_breakpoint.json',ident)
        require(ident==read_json(gate/'prefill_1_full_identity.json')==read_json(gate/'prefill_2_full_identity.json'),
                'Collection prefill differs from its two parity prefills')
        engine.save('root')
        root=engine.state
        for unit_name,kind,member,step,context in units:
            key=unit_name+'_'+plan['cases'][member]['id']
            engine.restore('root')
            engine.until(step)
            native_prefix(engine,native)
            if engine.finished or bool(engine.state.done[member]):
                status['units'][key]=dict(status='skipped_stopped',step=engine.state.step)
            else:
                outcome=run_unit(engine,member,folder/key,plan,kind,context,native,tokenizer,save,guard,memory)
                status['units'][key]=dict(status=outcome['status'],file=key+'/unit.json',
                                           branches=list(outcome['branches']),checks=outcome['checks'])
            engine.restore('root')
            require(engine.state is root,'Root snapshot lost')
            save('saved_'+key)
    finally:
        release_engine(engine)
        del engine,initial
        gc.collect()


def collect(chat, old, plan, prompts, study, run, folder, index, status, save, guard, memory):
    collect_panel(chat,old,plan,prompts,study,run,folder,index,status,save,guard,memory)
    from scripts.direction2_constructs_late import collect_late
    collect_late(chat,old,plan,study,folder,index,status,save,guard,memory)
