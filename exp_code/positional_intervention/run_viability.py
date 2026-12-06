"""Run the frozen, dose-matched positional study in fresh native-model processes."""

import argparse
import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import traceback

import numpy as np

from exp_code.common.debug_config import resolve_batch
from .analyze import read_json, require, sha256, write_json
from .run_batch import ROOT, TimeLimit, environment, source_files, validate_design
from .run_paired_quote import ENV_ID, utc
from .viability_analysis import validate_pair
from .viability_device import CONFIG, guard, native_model
from .viability_math import calibrate, dose_metrics, select_arm

MODULE = 'exp_code.positional_intervention.run_viability'


def identities(study):
    design = read_json(study/'plan.json')
    cfg = read_json(CONFIG)
    require(sha256(study/'plan.json') == (study/'plan.sha256').read_text().strip()
            and cfg == design['config'] and sha256(CONFIG) == design['design_sha256'], 'Preregistered plan changed')
    previous = ROOT/cfg['previous_study']
    require(sha256(previous/'frozen.json') == design['previous_frozen_sha256'], 'Changed prior replication identity')
    pilot = read_json(ROOT/cfg['pilot'])
    validate_design(pilot, read_json(ROOT/pilot['run_config']))
    sources = source_files()
    old = read_json(previous/'frozen.json')
    require(all(sources.get(k) == v for k,v in old['source'].items()), 'Previously validated native source differs')
    deps = environment()
    require(all(deps[k] == old['environment'][k] for k in ENV_ID), 'Python or allocator identity differs')
    extra = [str(CONFIG.relative_to(ROOT)), cfg['pilot'], pilot['run_config'], 'scripts/direction2_viability.sbatch',
             str((previous/'job-14229213/loading/loading_validation.json').relative_to(ROOT))]
    return dict(plan_sha256=sha256(study/'plan.json'), source=sources, files={k:sha256(ROOT/k) for k in extra},
                environment={k:deps[k] for k in ENV_ID})


def freeze(study):
    identity = identities(study)
    with tarfile.open(study/'source.tar.gz', 'x:gz') as archive:
        for name in sorted(identity['source'].keys() | identity['files'].keys()):
            archive.add(ROOT/name, arcname=name)
    path = study/'source_freeze.json'
    write_json(path, dict(utc=utc(), identity=identity, archive_sha256=sha256(study/'source.tar.gz')))
    (study/'source_freeze.sha256').write_text(sha256(path)+'\n')
    print('SOURCE_FROZEN',sha256(path),flush=True)


def verify(study):
    path = study/'source_freeze.json'
    require(sha256(path) == (study/'source_freeze.sha256').read_text().strip() and
            identities(study) == read_json(path)['identity'], 'Frozen source or execution identity changed')
    return sha256(path)


def qualifying(primary, arms):
    if len(primary) != 2 or any(w.get('status') != 'complete' for w in primary):
        return []
    return [arm for arm in arms if all(w['arms'][arm]['status'] == 'complete' and
                                       w['arms'][arm]['coherent'] for w in primary)]


def choose(engine, tokenizer, config, arm, focus):
    if engine.state.step != config['step'] or engine.finished or bool(engine.state.done[focus]):
        return dict(eligible=False,reason='focus stopped before the requested edit')
    low,high = config['lexical']['search_rows']
    src = np.asarray(engine.state.sc_logits[focus,low:high+1],dtype=np.float32)
    site = select_arm(src,np.asarray(engine.state.canvas[focus]),config,arm,lambda t:tokenizer.decode([t]))
    if not site['eligible']:
        return dict(eligible=False,site=site,reason=site['reason'])
    engine._editable(focus,site['left'])
    engine._editable(focus,site['right'])
    idx = site['left']-low
    dose = calibrate(src[idx:idx+2],site['token'],str(engine.state.sc_logits.dtype),config['dose'])
    return dict(eligible=dose['eligible'], reason=dose['reason'], site=site, calibration=dose, rows_editable=True)


def check_device_doses(engine, case_dir, chosen, focus, config):
    from .resident_position import move, _event_digest, _isolation
    from jax import effects_barrier
    site, calibration = chosen['site'], chosen['calibration']
    base, cache, trace = engine.state, engine.cache, _event_digest(engine.recorder.events)
    name = 'viability_device_dose'
    require(name not in engine.snapshots, 'Device dose snapshot collision')
    engine.save(name)
    measured = {}
    try:
        for key,src,dst in [('right',site['left'],site['right']),('left',site['right'],site['left'])]:
            engine.restore(name)
            edit = move(engine,src,dst,site['token'],calibration[key]['fraction'],focus)
            measured[key] = edit
            write_json(case_dir/'device_doses.json',measured)
            _isolation(base,engine.state,focus,src,dst,cache,engine)
            for label,field in [('request','requested_delta'),('loss','actual_source_loss'),('gain','actual_destination_gain')]:
                require(abs(calibration[key][label]-edit[field]) < 1e-7, 'Device and frozen CPU dose disagree')
    finally:
        effects_barrier()
        engine.restore(name)
        require(engine.state is base and engine.cache is cache and trace == _event_digest(engine.recorder.events),
                'Failed to restore the pre-continuation device check')
        del engine.snapshots[name]
    measured['dose'] = dose_metrics([dict(gain=e['actual_destination_gain'],loss=e['actual_source_loss'])
                                     for e in measured.values()], calibration['nominal'], config['dose'])
    require(measured['dose']['eligible'],'Realized doses do not satisfy the preregistered match')
    measured['restored'] = True
    write_json(case_dir/'device_doses.json',measured)


def collect_case(chat, previous, case_id, config, arms, folder, state, save, memory, smoke=None):
    import dialog
    from exp_code.semantic_intervention.debug_console import prepare_canvas
    from .batch_gates import breakpoint_identity, compare_events, tree_identity, verify_mbpp
    from .memory_audit import release_engine
    from .resident_position import probe
    batch,focus,seed = resolve_batch(previous,case_id)
    expected = (2,100008) if case_id == config['primary_case'] else (config['conditional_cases'].index(case_id),100009)
    require((focus,seed)==expected, 'Foreign case, focus or seed')
    prompts = [dialog.Conversation(dialog.User(c['prompt'])).as_text(format=chat.tokenizer.FORMAT) for c in batch]
    inputs = chat._get_inputs(prompt=prompts, images=None, add_bos=True, has_batch_dim=True, sharding=None)
    write_json(folder/'case.json',dict(batch=batch,focus=focus,seed=seed,prompts=prompts,tokenized=tree_identity(inputs)))
    del inputs
    native = folder/'mbpp_gate'
    state.update(status='matched_native_gate',arms={a:{'status':'pending'} for a in arms})
    save()
    gate = verify_mbpp(chat,prompts,seed,focus,native,guard,memory=memory,cleanup=True)
    require(gate['status']=='passed' and gate['checks'] and all(gate['checks'].values()),'Matched MBPP gate failed')
    if smoke is not None:
        require(np.array_equal(np.load(smoke),np.load(native/'native_tokens.npy')), 'Independent native generations differ')
    gc.collect()
    guard('fresh breakpoint and eligibility',240)
    engine,initial = prepare_canvas(chat,prompts,seed)
    try:
        engine.until(config['step'])
        identity = breakpoint_identity(engine,initial)
        write_json(folder/'breakpoint.json',identity)
        require(identity == read_json(native/'prefill_1_full_identity.json') == read_json(native/'prefill_2_full_identity.json'),
                'Third full state, cache or trace differs')
        with np.load(native/'native_events.npz') as data:
            arr = {k:data[k][:engine.state.step] for k in data.files}
            diff = compare_events([{k:v[i] for k,v in arr.items()} for i in range(engine.state.step)],engine.recorder.events)
        write_json(folder/'breakpoint_native_diff.json',diff)
        require(not diff,'Fresh breakpoint native evidence differs')
        selection = {a:choose(engine,chat.tokenizer,config,a,focus) for a in arms}
        write_json(folder/'baseline_selection.json',selection)
        state.update(status='collecting',native_focus_stop=gate['focus_stop_step'],breakpoint_sha256=sha256(folder/'breakpoint.json'))
        save()
        for arm,choice in selection.items():
            if not choice['eligible']:
                state['arms'][arm] = dict(status='skipped',reason=choice['reason'],choice=choice)
                save()
                continue
            site, plan = choice['site'],choice['calibration']
            path = folder/arm
            path.mkdir()
            state['arms'][arm] = dict(status='device_doses',choice=choice)
            save()
            guard('both stored-device edits',120)
            check_device_doses(engine,path,choice,focus,config)
            for key,src,dst in [('right',site['left'],site['right']),('left',site['right'],site['left'])]:
                guard('five native branches '+arm+' '+key,max(150,1.35*(35+25*gate['continuation_seconds']/max(1,gate['continuation_steps']))))
                state['arms'][arm]['status'] = 'collecting_'+key
                save()
                probe(engine,source=src,target=dst,token=site['token'],fraction=plan[key]['fraction'],horizon=config['horizon'],
                      batch=focus,case_id=case_id,seed=seed,tokenizer=chat.tokenizer,output=path/key,neighbors=site['neighbors'],
                      memory=memory,host_controls=True)
            require(identity == breakpoint_identity(engine,initial),'Final full state differs from pristine breakpoint')
            result = validate_pair(path,site,plan,config,native,focus,seed,case_id)
            state['arms'][arm] = dict(status='complete',coherent=result['spatial']['coherent'],result=str(path/'paired_result.json'),
                                     sha256=sha256(path/'paired_result.json'),choice=choice)
            save()
    finally:
        release_engine(engine)
        gc.collect()
    state['status'] = 'complete'
    save()


def worker(study,run,name,devices,arms):
    from exp_code.semantic_intervention.debug_console import verify_checkpoint
    from .memory_audit import MemoryAudit, release_engine
    from .viability_tracing import trace_transport
    folder = run/name
    folder.mkdir()
    design = read_json(study/'plan.json')
    config = design['config']
    state = dict(status='starting', started=utc(), source_freeze_sha256=verify(study), cases={}, worker=name)
    def save():
        state['updated'] = utc()
        write_json(folder/'worker.json',state)
        print('VIABILITY_WORKER',name,state['status'],{c:{a:v['status'] for a,v in b.get('arms',{}).items()}
                                                       for c,b in state['cases'].items()},flush=True)
    save()
    memory = MemoryAudit(folder/'memory.jsonl')
    try:
        with native_model(folder/'loading',devices) as (chat,previous,pilot,loading), trace_transport(devices) as transport:
            state.update(status='gsm_gate',hardware=[{k:g[k] for k in ('name','uuid','driver_version','memory.total')}
                                                    for g in loading['gpus']],load_attempts=loading['load_attempts'])
            save()
            native = folder/'native_gate'
            native.mkdir()
            guard('GSM native checkpoint gate',450)
            gate = verify_checkpoint(chat,previous,native)
            require(read_json(native/'checkpoint_gate.json')['passed'],'Native checkpoint parity failed')
            release_engine(gate[0])
            del gate
            gc.collect()
            cases = [config['primary_case']]
            smoke = folder/'loading/native_tokens.npy'
            if name == 'conditional':
                decision = read_json(run/'status.json')
                require(decision['advance']==arms and arms, 'Conditional arms were not triggered')
                cases = config['conditional_cases']
                policy = read_json(ROOT/config['previous_study']/'frozen.json')['config']['holdout']
                batch = design['conditional_cases']
                require([c['id'] for c in batch] == policy['expected_batch'], 'Foreign conditional batch')
                previous = {**previous,'plans':{**previous['plans'],'mbpp':{**previous['plans']['mbpp'],
                                            'batch_index_offset':policy['batch_index'],'cases':batch}}}
                smoke = None
            for case in cases:
                state['status'] = 'case_'+case
                path = folder/case.replace(':','-')
                path.mkdir()
                unit = state['cases'][case] = {}
                collect_case(chat,previous,case,config,arms,path,unit,save,memory,smoke)
            state.update(status='complete',transport=transport,ended=utc())
            save()
    except BaseException as exc:
        state.update(status='walltime_deferred' if isinstance(exc,TimeLimit) else 'failed',error=repr(exc),
                     traceback=traceback.format_exc(),ended=utc())
        save()
        raise


def saved_worker(folder,source_hash,case_id,arms):
    state = read_json(folder/'worker.json')
    require(state['status']=='complete' and state['source_freeze_sha256']==source_hash and state['load_attempts']==1 and
            read_json(folder/'loading/loading.json')['status']=='passed' and read_json(folder/'native_gate/checkpoint_gate.json')['passed'],
            'Completed worker identity, load or native gate invalid')
    path = folder/case_id.replace(':','-')
    case = state['cases'][case_id]
    gate = read_json(path/'mbpp_gate/gate.json')
    require(case['status']=='complete' and gate['status']=='passed' and all(gate['checks'].values()) and
            sha256(path/'breakpoint.json')==case['breakpoint_sha256'] and not read_json(path/'breakpoint_native_diff.json')
            and set(case['arms'])==set(arms),'Worker failed matched native or fresh-prefill checks')
    selection=read_json(path/'baseline_selection.json')
    for arm,record in case['arms'].items():
        require(record['choice']==selection[arm], 'Baseline decision changed')
        if record['status']=='skipped':
            require(not selection[arm]['eligible'] and record['reason'] and not (path/arm).exists(),'Unsupported skip')
        else:
            p=path/arm
            require(record['status']=='complete' and selection[arm]['eligible'] and sha256(p/'paired_result.json')==record['sha256']
                    and read_json(p/'device_doses.json')['restored'],'Incomplete or invalid paired result')
            scored=read_json(p/'paired_result.json')
            for direction,detail in scored['directions'].items():
                require(all(sha256(p/direction/f)==h for f,h in detail['raw_file_hashes'].items()),'Raw evidence changed')
            require(scored['status']=='complete' and record['coherent']==scored['spatial']['coherent'],'Invalid score')
    return dict(status='complete',worker=str(folder),hardware=state['hardware'],arms=case['arms'],native_stop=case['native_focus_stop'])


def child(study,run,name,devices,arms):
    remaining = guard('new process '+name,900)
    args=[sys.executable,'-u','-m',MODULE,'--action','worker','--study',str(study),'--devices',str(devices),
          '--name',name,'--arms',*arms]
    with (run/(name+'.out')).open('x') as out,(run/(name+'.err')).open('x') as err:
        proc=subprocess.Popen(args,cwd=ROOT,stdout=out,stderr=err)
        try:
            code=proc.wait(timeout=max(1,remaining-75))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if code==3:
        raise TimeLimit(name+' deferred at a time check')
    require(code==0, f'{name} exited {code}. See {run/name} and worker logs.')


def science(study,run,devices):
    config=read_json(study/'plan.json')['config']
    stamp=verify(study)
    path=run/'status.json'
    require(not path.exists(),'Refusing to overwrite science attempt')
    state=dict(stage='starting',started=utc(),source_freeze_sha256=stamp,job_id=os.environ['SLURM_JOB_ID'],
               devices=devices,primary={},conditional={'status':'conditional'})
    def save():
        state['updated']=utc()
        write_json(path,state)
        print('VIABILITY_STUDY',state['stage'],{n:v['status'] for n,v in state['primary'].items()},flush=True)
    try:
        save()
        for index in range(1,config['primary_processes']+1):
            name='primary_'+str(index)
            state['stage']=name
            state['primary'][name]={'status':'started'}
            save()
            child(study,run,name,devices,config['arms'])
            data=saved_worker(run/name,stamp,config['primary_case'],config['arms'])
            if index>1:
                require(data['hardware']==state['primary']['primary_1']['hardware'],'Primary devices differ between processes')
            state['primary'][name]=data
            save()
        advance=qualifying(list(state['primary'].values()),config['arms'])
        state.update(advance=advance,stage='primary_complete')
        state['conditional']={'status':'pending' if advance else 'not_triggered','arms':advance}
        save()
        if advance:
            state['stage']='conditional'
            save()
            child(study,run,'conditional',devices,advance)
            checks={c:saved_worker(run/'conditional',stamp,c,advance) for c in config['conditional_cases']}
            require(all(r['hardware']==state['primary']['primary_1']['hardware'] for r in checks.values()),
                    'Conditional hardware placement differs')
            state['conditional']=dict(status='complete',cases=checks,arms=advance)
        state['stage']='complete'
    except BaseException as exc:
        state.update(error=repr(exc),traceback=traceback.format_exc(),stage='walltime_deferred' if isinstance(
                     exc,(TimeLimit,subprocess.TimeoutExpired)) else 'failed')
        raise
    finally:
        state['ended']=utc()
        save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['freeze','science','worker'],required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--devices',type=int,choices=[1,2])
    parser.add_argument('--name',choices=['primary_1','primary_2','conditional'])
    parser.add_argument('--arms',nargs='+',choices=['quote','lexical'])
    args=parser.parse_args()
    study=args.study.resolve()
    if args.action=='freeze':
        freeze(study)
        return
    run=study/('job-'+os.environ['SLURM_JOB_ID'])
    def terminate(signum,frame):
        raise InterruptedError('Slurm sent termination')
    signal.signal(signal.SIGTERM,terminate)
    try:
        if args.action=='science':
            science(study,run,args.devices)
        else:
            worker(study,run,args.name,args.devices,args.arms)
    except (TimeLimit,subprocess.TimeoutExpired) as exc:
        print(exc,file=sys.stderr)
        sys.exit(3)


if __name__=='__main__':
    main()
