"""Single-prompt confirmation with BF16-centered edits and a physical zero-dose sham."""

import argparse
from contextlib import contextmanager
import gc
import os
from pathlib import Path
import signal
import traceback
from unittest.mock import patch

import jax
import numpy as np

from exp_code.common.debug_config import resolve_batch
from exp_code.positional_intervention import resident_position as position
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from exp_code.positional_intervention.analyze_reproducibility import compare_event_files
from exp_code.positional_intervention.batch_gates import breakpoint_identity, compare_events, verify_mbpp
from exp_code.positional_intervention.memory_audit import MemoryAudit, release_engine, state_signature
from exp_code.positional_intervention.position_math import probabilities, relocate_rows
from exp_code.positional_intervention.run_batch import ROOT, TimeLimit
from exp_code.positional_intervention.run_paired_quote import utc
from exp_code.positional_intervention.run_viability import check_device_doses, verify
from exp_code.positional_intervention.viability_analysis import prediction, validate_pair
from exp_code.positional_intervention.viability_device import guard, native_model
from exp_code.positional_intervention.viability_math import select_arm
from exp_code.positional_intervention.viability_representation import compare
from exp_code.positional_intervention.viability_tracing import trace_transport


@contextmanager
def centered(sham=False):
    """Change only the gauge of the two requested rows before native BF16 storage."""
    def relocation(rows,t,f):
        original,record=relocate_rows(rows,t,f)
        if record['exact_noop'] and not sham:
            return original,record
        if sham:
            require(f==0,'Physical sham must transfer zero requested mass')
        return original-original.max(axis=1,keepdims=True),dict(record,exact_noop=False,
                      representation='centered BF16 zero-sham' if sham else 'centered BF16')
    with patch.object(position,'relocate_rows',relocation):
        yield


def sham_controls(engine,tokenizer,site,case,seed,focus,cfg,folder,native):
    folder.mkdir()
    base,cache=engine.state,engine.cache
    digest=position._event_digest(engine.recorder.events)
    saved='centered_sham'
    engine.save(saved)
    first,last=site['left']-6,site['right']+6
    tokens=[site['token'],*site['neighbors']]
    results={}
    projections={}
    stem=case.replace(':','-')+'.npz'
    try:
        for label in ('baseline','sham','repeat_sham'):
            engine.restore(saved)
            path=folder/label
            path.mkdir()
            observations=[position.observe(engine,focus,first,last,tokens,'before_edit')]
            control_tv=[0.,0.]
            if label!='baseline':
                with centered(sham=True):
                    edit=position.move(engine,site['left'],site['right'],site['token'],0.,focus)
                position._isolation(base,engine.state,focus,site['left'],site['right'],cache,engine)
                idx=slice(site['left'],site['right']+1)
                p=probabilities(np.asarray(base.sc_logits[focus,idx],dtype=np.float32))
                q=probabilities(np.asarray(engine.state.sc_logits[focus,idx],dtype=np.float32))
                control_tv=(.5*np.abs(q-p).sum(axis=1)).tolist()
                write_json(path/'physical_edit.json',dict(edit=edit,zero_tv=control_tv))
                del p,q
                observations.append(position.observe(engine,focus,first,last,tokens,'after_edit'))
            for _ in range(cfg['horizon']):
                if engine.finished or bool(engine.state.done[focus]):
                    break
                engine.step()
                observations.append(position.observe(engine,focus,first,last,tokens,'next_model_prediction'))
            jax.effects_barrier()
            engine.recorder.export(path,focus,case,seed,tokenizer)
            write_json(path/'position_trace.json',observations)
            state=state_signature(engine.state)
            write_json(path/'full_state.json',state)
            results[label]=dict(end=engine.state.step,stopped=bool(engine.state.done[focus]),state=state,
                       events=position._event_digest(engine.recorder.events),zero_tv=control_tv,
                       decoded=tokenizer.decode(engine.state.canvas[focus]))
            records=prediction(observations,cfg['step']+1)['records']
            projections[label]={(r['position'],r['token_id']):r['probability'] for r in records
                                if r['position'] not in (site['left'],site['right'])}
            write_json(path/'branch.json',results[label])
    finally:
        jax.effects_barrier()
        engine.restore(saved)
        require(engine.state is base and engine.cache is cache and position._event_digest(engine.recorder.events)==digest,
                'Sham did not restore the pristine breakpoint')
        del engine.snapshots[saved]
    require(results['sham']==results['repeat_sham'],'Centered zero-dose repeat diverged in state or trace')
    baseline=results['baseline']
    candidate=results['sham']
    parity=compare_event_files(native/'native_events.npz',folder/'baseline'/stem,focus=focus)
    require(parity['equal'] and parity['common_steps']==list(range(1,baseline['end']+1)), 'Sham baseline differs from native')
    stop=read_json(native/'gate.json')['focus_stop_step']
    require((stop is not None and stop<=baseline['end'])==baseline['stopped'] and
            (not baseline['stopped'] or stop==baseline['end']), 'Sham baseline stop differs from native')
    write_json(folder/'baseline_native.json',parity)
    with np.load(folder/'baseline'/stem) as a,np.load(folder/'sham'/stem) as b:
        common=min(len(a['sampled']),len(b['sampled']))
        changed={k:np.count_nonzero(a[k][:common]!=b[k][:common],axis=1).tolist() for k in ('sampled','accepted','after')}
    a,b=projections['baseline'],projections['sham']
    require(a.keys()==b.keys() and len(a)==12*4,'Sham comparison rows are incomplete')
    delta=max(abs(a[k]-b[k]) for k in a)
    checks=dict(all_steps_and_focus_stop_equal=(baseline['end'],baseline['stopped'])==(candidate['end'],candidate['stopped']),
                focus_discrete_equal=not any(any(steps) for steps in changed.values()), step3_unedited_within_tolerance=delta<=1e-6,
                immediate_tv_within_tolerance=max(candidate['zero_tv'])<=.001)
    summary=dict(passed=all(checks.values()),checks=checks,stops={k:v['end'] for k,v in results.items()},changed=changed,
                 max_step3_unedited_delta=delta,zero_tv=candidate['zero_tv'],
                 full_state_equal=baseline['state']==candidate['state'],full_events_equal=baseline['events']==candidate['events'],
                 decoded_equal=baseline['decoded']==candidate['decoded'],repeat_exact=True,restored=True)
    write_json(folder/'evaluation.json',summary)
    return summary


def calibrated(rows,site,cfg):
    comparison=compare(rows,site['token'],cfg['dose'])
    result=comparison['representations']['centered']
    plan=dict(eligible=result['passes'],nominal=comparison['nominal'],raw=comparison)
    for direction,cap in zip(('right','left'),comparison['capacities']):
        details=result[direction]
        plan[direction]=dict(request=plan['nominal'],fraction=plan['nominal']/cap,loss=details['loss'],gain=details['gain'])
    return plan


def execute(study,run,count):
    import dialog
    from exp_code.semantic_intervention.debug_console import prepare_canvas,verify_checkpoint
    folder=run/'centered_confirmation'
    folder.mkdir()
    cfg=read_json(study/'plan.json')['config']
    protocol=read_json(study/'centered_plan.json')
    freeze=read_json(study/'centered_freeze.json')
    require(sha256(study/'centered_plan.json')==freeze['plan']==(study/'centered_plan.sha256').read_text().strip()
            and all(sha256(ROOT/k)==v for k,v in freeze['source'].items()),'Centered experiment source or plan changed')
    state=dict(status='starting',started=utc(),primary_identity=verify(study),plan=freeze['plan'])
    def save():
        state['updated']=utc()
        write_json(folder/'manifest.json',state)
        print('CENTERED_CONFIRMATION',state['status'],flush=True)
    save()
    try:
        primary=read_json(run/'status.json')
        require(primary['stage']=='complete','Primary experiment has not finished')
        if 'quote' in primary['advance']:
            state['status']='not_triggered_primary_quote_advanced'
            return
        guard('independent centered confirmation',1100)
        memory=MemoryAudit(folder/'memory.jsonl')
        with native_model(folder/'loading',count) as (chat,previous,pilot,loading),trace_transport(count):
            hw=[{k:g[k] for k in ('name','uuid','driver_version','memory.total')} for g in loading['gpus']]
            require(hw==primary['primary']['primary_1']['hardware'],'Different hardware from primary')
            state.update(status='native_gates',hardware=hw)
            save()
            gsm=folder/'native_gate'
            gsm.mkdir()
            guard('centered GSM gate',450)
            checked=verify_checkpoint(chat,previous,gsm)
            require(read_json(gsm/'checkpoint_gate.json')['passed'],'GSM native gate failed')
            release_engine(checked[0])
            del checked
            gc.collect()
            case=protocol['case']
            batch,focus,seed=resolve_batch(previous,case)
            require([c['id'] for c in batch]==protocol['batch'] and (focus,seed)==(protocol['focus'],protocol['seed']),
                    'Unexpected centered case, batch, or seed')
            prompts=[dialog.Conversation(dialog.User(c['prompt'])).as_text(format=chat.tokenizer.FORMAT) for c in batch]
            native=folder/'mbpp_gate'
            gate=verify_mbpp(chat,prompts,seed,focus,native,guard,memory=memory,cleanup=True)
            require(gate['status']=='passed' and all(gate['checks'].values()) and np.array_equal(
                    np.load(folder/'loading/native_tokens.npy'),np.load(native/'native_tokens.npy')), 'Matched native gate failed')
            engine,initial=prepare_canvas(chat,prompts,seed)
            try:
                engine.until(cfg['step'])
                identity=breakpoint_identity(engine,initial)
                write_json(folder/'breakpoint.json',identity)
                require(identity==read_json(native/'prefill_1_full_identity.json')==read_json(native/'prefill_2_full_identity.json'),
                        'Centered fresh breakpoint differs')
                with np.load(native/'native_events.npz') as evidence:
                    arr={k:evidence[k][:engine.state.step] for k in evidence.files}
                    require(not compare_events([{k:v[i] for k,v in arr.items()} for i in range(engine.state.step)],
                                               engine.recorder.events), 'Centered native trace prefix differs')
                if engine.finished or bool(engine.state.done[focus]) or engine.state.step!=cfg['step']:
                    state.update(status='ineligible',reason='focus stopped before edit')
                    return
                raw=np.asarray(engine.state.sc_logits[focus,36:50],dtype=np.float32)
                site=select_arm(raw,np.asarray(engine.state.canvas[focus]),cfg,'quote',lambda t:chat.tokenizer.decode([t]))
                state['site']=site
                if not site['eligible']:
                    state.update(status='ineligible',reason=site['reason'])
                    return
                engine._editable(focus,42)
                engine._editable(focus,43)
                plan=calibrated(raw[6:8],site,cfg)
                write_json(folder/'dose_plan.json',plan)
                if not plan['eligible']:
                    state.update(status='ineligible',reason='centered nominal dose failed numerical limits')
                    return
                state['status']='physical_sham'
                save()
                guard('untouched and two physical shams',180)
                sham=sham_controls(engine,chat.tokenizer,site,case,seed,focus,cfg,folder/'sham_controls',native)
                state['sham']=sham
                if not sham['passed']:
                    state['status']='sham_sensitive'
                    return
                path=folder/'pair'
                path.mkdir()
                with centered():
                    check_device_doses(engine,path,dict(site=site,calibration=plan),focus,cfg)
                    for d,src,dst in [('right',42,43),('left',43,42)]:
                        guard('centered '+d+' five-branch probe',max(150,1.35*(35+25*gate['continuation_seconds']/max(1,gate['continuation_steps']))))
                        state['status']='collecting_'+d
                        save()
                        position.probe(engine,source=src,target=dst,token=site['token'],fraction=plan[d]['fraction'],
                            horizon=cfg['horizon'],batch=focus,case_id=case,seed=seed,tokenizer=chat.tokenizer,
                            output=path/d,neighbors=site['neighbors'],memory=memory,host_controls=True)
                require(identity==breakpoint_identity(engine,initial),'Centered experiment failed final full restoration')
                result=validate_pair(path,site,plan,cfg,native,focus,seed,case)
                state.update(status='complete',coherent=result['spatial']['coherent'],result=str(path/'paired_result.json'),
                             sha256=sha256(path/'paired_result.json'))
            finally:
                release_engine(engine)
                gc.collect()
    except BaseException as e:
        state.update(status='walltime_deferred' if isinstance(e,TimeLimit) else 'failed',error=repr(e),traceback=traceback.format_exc())
        raise
    finally:
        state['ended']=utc()
        save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--devices',type=int,choices=[1,2],required=True)
    args=parser.parse_args()
    def stop(signum,frame):
        raise InterruptedError('Allocation sent termination')
    signal.signal(signal.SIGTERM,stop)
    execute(args.study.resolve(),args.study.resolve()/('job-'+os.environ['SLURM_JOB_ID']),args.devices)
