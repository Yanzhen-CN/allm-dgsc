"""Baseline-only diagnostic controls; use the unchanged native debugger step."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
import jax
from .analyze import write_json,write_csv
from .batch_gates import breakpoint_identity, save_events
from .memory_audit import state_signature
from .resident_position import observe, move, _event_digest
from .analyze_reproducibility import compare_event_files, keyed_observations


def run_controls(engine,initial,*,output,tokenizer,case_id,seed,focus,source,target,
                 tokens,horizon=5,mode='primary',native_events=None,memory=None,guard=lambda *a:None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if mode not in ('primary','order'):raise ValueError('Unknown diagnostic mode')
    if not 1<=horizon<=5:raise ValueError('At most five continuation steps')
    engine._editable(focus,source);engine._editable(focus,target)
    start,end=max(0,min(source,target)-6),min(engine.sampler.canvas_length-1,max(source,target)+6)
    base=engine.state;cache=engine.cache;base_trace=_event_digest(engine.recorder.events)
    measure=memory or (lambda *a,**k:None)
    identity=breakpoint_identity(engine,initial);write_json(output/'breakpoint_identity.json',identity)
    label='__repro_'+str(time.time_ns());old_limit=engine.max_snapshots
    engine.max_snapshots=max(old_limit,len(engine.snapshots)+1);engine.save(label);engine.max_snapshots=old_limit
    branches=[('baseline',False,False,tokens),('instrumented',True,False,tokens),
              ('noop',False,True,tokens),('repeat_baseline',False,False,tokens)]
    if mode=='order':branches=[('order_a',False,False,tokens),('order_b',False,False,[tokens[1],tokens[0],*tokens[2:]]),('order_a_repeat',False,False,tokens)]
    report=dict(status='running',mode=mode,base_completed_step=base.step,horizon=horizon,
        case_id=case_id,seed=seed,focus=focus,branches={},checks={},nonzero_interventions=0)
    write_json(output/'controls.json',report)
    try:
        reference=None
        for name,hashed,noop,watched in branches:
            guard('control '+name,90)
            engine.restore(label);measure('control_'+name+'_restored',engine)
            before=engine.state
            observations=[observe(engine,focus,start,end,watched,'before_edit')]
            edit=None
            if noop:
                edit=move(engine,source,target,tokens[0],0.,focus)
                if engine.state is not before or not edit['exact_noop']:raise AssertionError('No-op changed state')
                observations.append(observe(engine,focus,start,end,watched,'after_edit'))
            fingerprints=[]
            folder=output/name;folder.mkdir()
            if hashed:fingerprints.append(breakpoint_identity(engine,initial))
            began=time.monotonic();measure('control_'+name+'_before_advance',engine)
            for _ in range(horizon):
                if engine.finished or bool(engine.state.done[focus]):break
                engine.step()
                observations.append(observe(engine,focus,start,end,watched,'next_model_prediction'))
                if hashed:
                    fingerprints.append(breakpoint_identity(engine,initial))
                    np.savez_compressed(folder/f'watched_rows_step{engine.state.step}.npz',
                        sc_logits=np.asarray(engine.state.sc_logits[focus,start:end+1],dtype=np.float32),
                        canvas=np.asarray(engine.state.canvas),done=np.asarray(engine.state.done))
            jax.effects_barrier()
            save_events(folder/'events.npz',engine.recorder.events)
            write_json(folder/'position_trace.json',observations)
            write_csv(folder/'position_probabilities.csv',[r for o in observations for r in o['records']])
            signature=state_signature(engine.state);write_json(folder/'final_state_identity.json',signature)
            if hashed:write_json(folder/'fingerprints.json',fingerprints)
            branch=engine.recorder.export(folder,focus,case_id,seed,tokenizer)
            done=bool(engine.state.done[focus])
            stop_reason='step_cap' if engine.state.step>=engine.sampler.max_denoising_steps else 'adaptive' if done else 'probe_horizon'
            branch.update(completed_step=engine.state.step,focus_stopped=done,
                stop_reason=stop_reason,stop_reasons=json.dumps([stop_reason]),edits=list(engine.edits),
                observed_followups=engine.state.step-base.step,requested_followups=horizon,
                decoded_canvas=tokenizer.decode(engine.state.canvas[focus]),
                boundary_seconds=time.monotonic()-began,timing_scope='Includes tracing/hashing/export; not a latency benchmark.')
            write_json(folder/'branch.json',branch)
            comparison=None
            if reference is None:
                reference=(name,signature,keyed_observations(observations))
                if native_events is not None:
                    comparison=compare_event_files(native_events,folder/'events.npz',require_full=True)
                    write_json(folder/'native_comparison.json',comparison)
                    report['checks']['actual_probe_baseline_matches_native']=comparison['equal']
            else:
                comparison=compare_event_files(output/reference[0]/'events.npz',folder/'events.npz',require_full=True)
                values_equal=keyed_observations(observations)==reference[2]
                comparison.update(final_state_equal=signature==reference[1],keyed_observations_equal=values_equal)
                write_json(folder/'reference_comparison.json',comparison)
                # B is a measured observation-order condition, not an assumed pass.
                if mode=='primary' or name=='order_a_repeat':
                    report['checks'][name+'_equals_baseline']=comparison['equal'] and comparison['final_state_equal'] and values_equal
            report['branches'][name]=dict(path=str(folder),completed_step=branch['completed_step'],
                focus_stopped=done,stop_reason=branch['stop_reason'],observed_followups=branch['observed_followups'],edit=edit)
            measure('control_'+name+'_saved',engine)
            write_json(output/'controls.json',report)
            print('REPRO_CONTROL_SAVED',name,json.dumps(report['branches'][name]),flush=True)
            if not all(report['checks'].values()):raise AssertionError('Diagnostic control failed: '+json.dumps(report['checks']))
        report['status']='passed'
    except BaseException as error:
        report.update(status='failed',error=repr(error));raise
    finally:
        try:
            jax.effects_barrier();engine.restore(label)
            report['restored_state']=engine.state is base
            report['restored_cache']=engine.cache is cache
            report['restored_trace']=_event_digest(engine.recorder.events)==base_trace
            if not all(report[k] for k in ('restored_state','restored_cache','restored_trace')):raise AssertionError('Restoration failed')
            del engine.snapshots[label]
        except BaseException as error:
            report.update(status='failed',restoration_error=repr(error));raise
        finally:write_json(output/'controls.json',report)
    return report
