"""Branch only at a validated native breakpoint. Drop each arm before starting the next."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from block_sc import (CHANNELS, ROOT, STUDY, eligibility, layout, matches, probability_readout, protocol,
                      prove, signature, write_rows)
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json


def run_unit(engine,p,g,folder,tokenizer,save,guard,memory,native):
    from exp_code.positional_intervention.batch_gates import save_events
    from exp_code.positional_intervention.memory_audit import state_signature
    from exp_code.positional_intervention.resident_position import _event_digest
    from scripts.direction2_constructs_collect import native_prefix
    m, width = p['member'],p['canvas_length']
    ident = list(range(width))
    root = engine.state
    cache = engine.cache
    events = _event_digest(engine.recorder.events)
    folder.mkdir()
    write_json(folder/'geometry.json',g)
    unit=dict(status='collecting',layout=g['name'],branches={},checks={},breakpoint=root.step,
              denoising_cap=engine.sampler.max_denoising_steps)
    def record():
        write_json(folder/'unit.json',unit)
    record()
    engine.save('transport_native')
    try:
        prep=g['prep']
        write_rows(engine,m,prep,np.flatnonzero(np.asarray(prep)!=ident),True,True)
        common=engine.state
        common_sig=signature(common)
        native_sig=read_json(folder.parent/'step3_rows.json')
        prove(native_sig,common_sig,m,prep,True,True)
        require(np.asarray(common.canvas[m])[g['move']][g['start']:g['stop']].tolist()==g['target'],
                'Shared source does not contain the intended complete rearrangement')
        write_json(folder/'common_rows.json',common_sig)
        engine.save('transport_common')
        for arm in p['arms']:
            guard('whole-block '+arm,90)
            require(engine.restore('transport_common') is common and engine.cache is cache and
                    _event_digest(engine.recorder.events)==events,'Failed to restore common breakpoint')
            dest=folder/arm
            dest.mkdir()
            memory(g['name']+'_'+arm+'_restored',engine)
            canvas,sc=CHANNELS[arm]
            mapping=ident if arm=='identity_copy' else g['move']
            write_rows(engine,m,mapping,range(g['start'],g['stop']),canvas,sc)
            post=signature(engine.state)
            prove(common_sig,post,m,mapping,canvas,sc)
            write_json(dest/'imposed_rows.json',post)
            write_json(dest/'imposed_target_p.json',probability_readout(engine.state,m,g,p))
            del post
            observed=[]
            for _ in range(p['horizon']):
                if engine.finished or bool(engine.state.done[m]):
                    break
                engine.step()
                ids=np.asarray(engine.state.canvas[m])
                observed.append(dict(step=engine.state.step,canvas=ids.tolist(),text=tokenizer.decode(ids.tolist()),
                                     done=bool(engine.state.done[m]),matches=matches(ids,g,p),
                                     target_p=probability_readout(engine.state,m,g,p)))
            require(bool(observed),'Eligible focus produced no continuation')
            if g['name']=='native_left' and arm=='neither' and native is not None:
                native_prefix(engine,native)
                unit['checks']['unmodified_continuation_native']=True
            save_events(dest/'events.npz',engine.recorder.events)
            write_json(dest/'observations.json',observed)
            write_json(dest/'terminal.json',state_signature(engine.state))
            reason=('step_cap' if engine.state.step>=engine.sampler.max_denoising_steps else
                    'adaptive' if observed[-1]['done'] else 'horizon')
            rec=dict(arm=arm,observed=len(observed),last_step=engine.state.step,focus_done=observed[-1]['done'],
                     stop=reason,events=_event_digest(engine.recorder.events),files={n:sha256(dest/n) for n in
                     ('events.npz','observations.json','imposed_rows.json','imposed_target_p.json','terminal.json')})
            write_json(dest/'branch.json',rec)
            unit['branches'][arm]=rec
            for test,reference in [('identity_copy','neither'),('repeat_both','both'),('repeat_sc_only','sc_only')]:
                if arm==test:
                    base=unit['branches'][reference]
                    require(rec['events']==base['events'] and all(rec['files'][f]==base['files'][f] for f in
                            ('observations.json','imposed_rows.json','imposed_target_p.json','terminal.json')),
                            'Sham or restored repeat diverged: '+arm)
                    unit['checks'][arm+'_bitwise_equal']=True
            record()
            memory(g['name']+'_'+arm+'_saved',engine)
            save(g['name']+'_'+arm)
        unit['status']='complete'
    except BaseException as exc:
        unit.update(status='failed',error=repr(exc))
        raise
    finally:
        restored=engine.restore('transport_native')
        engine.snapshots.pop('transport_common',None)
        del engine.snapshots['transport_native']
        unit['checks']['restore']=restored is root and engine.cache is cache and _event_digest(engine.recorder.events)==events
        record()
        require(unit['checks']['restore'],'Native root restoration failed')
    return unit


def collect(chat,old,plan,prompts,registration,run,folder,index,status,save,guard,memory):
    import sentencepiece as spm
    from exp_code.positional_intervention.batch_gates import breakpoint_identity
    from exp_code.positional_intervention.memory_audit import release_engine
    from exp_code.semantic_intervention.debug_console import prepare_canvas
    from scripts.direction2_constructs_collect import native_prefix
    p=protocol()
    require([case['id'] for case in plan['cases']]==p['batch'] and plan['seed']==p['seed']
            and plan['horizon']==p['horizon'] and chat.canvas_length==p['canvas_length'], 'Foreign settings')
    parent=ROOT/p['parent']/('job-'+p['historical_job'])/f'worker_{index}'
    require(read_json(folder/'cases.json')==read_json(parent/'cases.json'),'Tokenized batch changed')
    gate=folder/'custom_gate'
    with np.load(gate/'native_events.npz',allow_pickle=False) as f:
        native={k:f[k] for k in f.files}
    tok=spm.SentencePieceProcessor(model_file=str(Path(old['checkpoint'])/'tokenizer.model'))
    guard('recompute original breakpoint',250)
    engine,initial=prepare_canvas(chat,prompts,p['seed'])
    try:
        engine.until(2)
        t2=breakpoint_identity(engine,initial)
        write_json(folder/'third_breakpoint.json',t2)
        require(t2==read_json(gate/'prefill_1_full_identity.json')==read_json(gate/'prefill_2_full_identity.json'),
                'Fresh step 2 differs from matched native gates')
        engine.until(p['step'])
        native_prefix(engine,native)
        screen=eligibility(native,p)
        require(not screen['native_left'] or (engine.state.step==p['step'] and not bool(engine.state.done[p['member']])),
                'Eligibility does not agree with live focus')
        write_json(folder/'eligibility.json',screen)
        status.update(eligibility=screen,protocol_sha256=sha256(STUDY/'protocol.json'))
        if screen['native_left']:
            root=engine.state
            write_json(folder/'step3_rows.json',signature(root))
            write_json(folder/'step3_identity.json',breakpoint_identity(engine,initial))
            end=(screen['end']+7) if screen['reserved_right'] else 40
            rows=np.arange(p['start'],end)
            raw={}
            for field in ('sc_logits','sc_embeddings'):
                values=np.asarray(getattr(root,field)[p['member'],rows])
                require(str(values.dtype)=='bfloat16','Unexpected native donor precision')
                raw[field]=values.view(np.uint16)
            np.savez_compressed(folder/'step3_donors.npz',positions=rows,**raw)
            del raw,values
        save('baseline_eligibility')
        for name in p['order'][str(index)]:
            if not screen[name]:
                status['units'][name]=dict(status='skipped_eligibility',checks=screen['checks'])
            else:
                unit=run_unit(engine,p,layout(p,name,screen['end']),folder/name,tok,save,guard,memory,native)
                status['units'][name]=dict(status=unit['status'],checks=unit['checks'],path=name+'/unit.json')
            save('finished_'+name)
    finally:
        release_engine(engine)


def worker(reg,run,index):
    from scripts import direction2_constructs_worker as gate
    original=gate.diagnosed_native
    @contextmanager
    def resident(*args,**kwargs):
        with original(*args,**kwargs) as model:
            from scripts import direction2_constructs_collect as existing
            with patch.object(existing,'collect',collect):
                yield model
    with patch.object(gate,'diagnosed_native',resident):
        gate.worker(reg,run,index,1)
