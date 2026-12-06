"""Approved, bounded fixed-H100 diagnostic. No nonzero interventions or input prompts."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from .analyze import read_json,write_json,sha256
from .run_batch import ROOT,environment,source_files,preflight_gpu,scheduler,checkpoint_identity,validate_design,command,TimeLimit

def utc():return datetime.now(timezone.utc).isoformat()
def digest(data):return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
def remaining(config,allocation=None):
    if config.get('walltime_mode','absolute')=='allocation':
        if allocation is None:raise ValueError('Allocation-based timing requires an actual scheduler end time')
        return allocation['end_epoch']-config.get('analysis_reserve_seconds',180)-time.time()
    deadline=datetime.fromisoformat(config['collection_deadline_utc']).timestamp()
    if allocation is not None:deadline=min(deadline,allocation['end_epoch'])
    return deadline-time.time()

def check_config(config):
    timing=config.get('walltime_mode','absolute')
    if timing not in ('absolute','allocation'):raise ValueError('Unknown walltime policy')
    if timing=='allocation':
        if any(config.get(k) is not None for k in ('collection_deadline_utc','report_deadline_utc')):
            raise ValueError('Allocation-based timing must not retain an expired study deadline')
        reserve=config.get('analysis_reserve_seconds',180)
        if type(reserve) is not int or not 60<=reserve<=600:raise ValueError('Invalid analysis time reserve')
    else:
        if datetime.fromisoformat(config['collection_deadline_utc']).tzinfo is None:
            raise ValueError('Study deadline requires an explicit timezone')
    if (config['processes'],config['breakpoint'],config['horizon'],config['source'],config['target'],config['tokens'])!=(3,2,5,42,43,[12234,2060,642,107]):
        raise ValueError('Diagnostic differs from approved scope')
    if config['maximum_nonzero_interventions']!=0:raise ValueError('Nonzero edits are not authorized')
    design=read_json(ROOT/config['pilot_config']);previous=read_json(ROOT/design['run_config'])
    validate_design(design,previous)
    return design,previous

def freeze(config_path,output):
    config=read_json(config_path);design,previous=check_config(config)
    original=read_json(ROOT/config['original_source_files'])
    actual=source_files()
    changed=[p for p,h in original.items() if actual.get(p)!=h]
    if changed:raise ValueError('Original scientific source changed: '+repr(changed))
    env=environment();reference=read_json(ROOT/config['reference_loading'])
    for key in ('python','executable','dependencies','flags','module_origins'):
        if env[key]!=reference['environment'][key]:raise ValueError('Environment changed since successful recovery: '+key)
    extras=[config_path.resolve(),ROOT/config['pilot_config'],ROOT/design['run_config'],ROOT/config['launcher']]
    data=dict(created_utc=utc(),config=config,source_files=actual,source_sha256=digest(actual),
        original_source_sha256=digest(original),original_scientific_sources_unchanged=True,
        added_sources=sorted(set(actual)-set(original)),environment=env,
        files={str(p.relative_to(ROOT)):sha256(p) for p in extras},
        reference_loading_sha256=sha256(ROOT/config['reference_loading']))
    if output.exists():raise FileExistsError(output)
    write_json(output,data)
    with tarfile.open(output.parent/'diagnostic_source.tar.gz','w:gz') as archive:
        for relative in sorted(set(actual)|set(data['files'])):archive.add(ROOT/relative,arcname=relative)
    print('FROZEN_DIAGNOSTIC',data['source_sha256'],flush=True)
    return data

def verify_frozen(path):
    frozen=read_json(path);config=frozen['config'];check_config(config)
    if source_files()!=frozen['source_files']:raise ValueError('Frozen source bytes changed')
    if any(sha256(ROOT/p)!=h for p,h in frozen['files'].items()):raise ValueError('Frozen configuration/launcher changed')
    if sha256(ROOT/config['reference_loading'])!=frozen['reference_loading_sha256']:raise ValueError('Successful loading reference changed')
    env=environment()
    for key in ('python','executable','dependencies','flags','module_origins'):
        if env[key]!=frozen['environment'][key]:raise ValueError('Frozen environment differs: '+key)
    return frozen,config

def validate_loading_reference(loading,reference):
    if loading.get('status')!='passed' or loading.get('generation_passed') is not True:
        raise ValueError('Loading/native generation did not pass')
    if loading['hardware']['device_kinds']!=['NVIDIA H100 PCIe'] or loading['checkpoint_identity']!=reference['checkpoint_identity']:
        raise ValueError('Unreviewed hardware/checkpoint identity')
    for key in ('case_id','focus','seed','batch','rendered_prompts','max_new_tokens',
                'static_max_out_length','canvas_length','max_denoising_steps'):
        if loading['generation'][key]!=reference['generation'][key]:
            raise ValueError('Original native-generation setting changed: '+key)

def worker(args):
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',mode=args.mode,index=args.index,started_utc=utc(),pid=os.getpid(),weight_load_attempts=0)
    def save():write_json(args.output/'worker.json',report)
    save();engine=None
    def terminated(signum,frame):raise KeyboardInterrupt('Termination requested; preserve diagnostics')
    previous_handler=signal.signal(signal.SIGTERM,terminated)
    try:
        frozen,config=verify_frozen(args.freeze);design,previous=check_config(config)
        report['source_sha256']=frozen['source_sha256'];report['environment']=environment();save()
        hardware=preflight_gpu();report['hardware']=hardware;save()
        loading=read_json(args.loading)
        if loading.get('status')!='passed' or not loading.get('generation_passed'):raise ValueError('Loading/native generation did not pass')
        if loading['hardware']['allocation']['job_id']!=os.environ.get('SLURM_JOB_ID'):raise ValueError('Foreign loading allocation')
        if hardware['nvidia_smi']!=loading['hardware']['nvidia_smi']:raise ValueError('Physical GPU changed between processes')
        if hardware['effective_jax_config']!=loading['hardware']['effective_jax_config']:raise ValueError('Effective JAX settings changed')
        def guard(operation,estimate):
            available=remaining(config,scheduler())
            report['last_admission']=dict(operation=operation,remaining_seconds=available,estimate_seconds=estimate,save_margin_seconds=120);save()
            if available<estimate+120:raise TimeLimit('Insufficient scheduler/study time: '+operation)
        guard('load and required gates',config['worker_admission_seconds'])
        import jax
        import numpy as np
        from .check_loading import require_capacity
        from .memory_audit import MemoryAudit,release_engine
        from exp_code.baselines.model_loading import load_model
        from exp_code.common.sc_sampler import SCSampler
        from exp_code.semantic_intervention.debug_console import verify_checkpoint,prepare_canvas
        from .batch_gates import verify_mbpp,breakpoint_identity,tree_identity
        from .repro_controls import run_controls
        import dialog
        memory=MemoryAudit(args.output/'memory.jsonl')
        require_capacity(loading['weight_memory'],loading['physical_memory_bytes'],jax.devices()[0].memory_stats()['bytes_limit'])
        identity=checkpoint_identity(previous['checkpoint'],lambda op,value:print(op,json.dumps(value),flush=True))
        if identity!=loading['checkpoint_identity']:raise ValueError('Checkpoint/tokenizer identity changed')
        write_json(args.output/'checkpoint_identity.json',identity)
        guard('weight load and gates',config['worker_admission_seconds'])
        print('REPRO_SINGLE_WEIGHT_LOAD_START',args.index,args.mode,flush=True)
        report['weight_load_attempts']=1;save()
        model,params,tokenizer,_=load_model(Path(previous['checkpoint']),1)
        jax.block_until_ready(params);leaves=jax.tree.leaves(params)
        parameter_bytes=sum(a.size*a.dtype.itemsize for a in leaves)
        if parameter_bytes!=loading['actual_parameter_bytes'] or len(leaves)!=len({id(a) for a in leaves}) or {str(a.dtype) for a in leaves}!={'bfloat16'}:
            raise AssertionError('Changed weight precision, byte count or duplicated arrays')
        report.update(parameter_bytes=parameter_bytes,parameter_arrays=len(leaves));del leaves;save()
        memory('model_loaded')
        chat=SCSampler(model=model,params=params,tokenizer=tokenizer,cache_length=previous['cache_length'],
            max_out_length=previous['max_new_tokens'],canvas_length=design['canvas_length'],max_denoising_steps=design['max_denoising_steps'])
        batch,focus,seed=validate_design(design,previous)
        prompts=[dialog.Conversation(dialog.User(c['prompt'])).as_text(format=tokenizer.FORMAT) for c in batch]
        if prompts!=loading['generation']['rendered_prompts']:raise AssertionError('Rendered prompts differ from loading generation')
        inputs=chat._get_inputs(prompt=prompts,images=None,add_bos=True,has_batch_dim=True,sharding=None)
        write_json(args.output/'case.json',dict(batch=batch,focus=focus,seed=seed,rendered_prompts=prompts,
            tokenized_input_identity=tree_identity(inputs),tokens={str(t):tokenizer.decode([t]) for t in config['tokens']},
            canvas_length=chat.canvas_length,static_max_out_length=chat.max_out_length,max_denoising_steps=chat.max_denoising_steps))
        del inputs
        native_dir=args.output/'native_gate';native_dir.mkdir()
        guard('native checkpoint gate',720);memory('native_gate_before')
        gate=verify_checkpoint(chat,previous,native_dir)
        memory('native_gate_saved',gate[0]);release_engine(gate[0]);del gate;gc.collect();memory('native_gate_after_release')
        report['native_gate']='passed';save()
        gate=verify_mbpp(chat,prompts,seed,focus,args.output/'mbpp_gate',guard,memory=memory,cleanup=True)
        report['mbpp_gate']=gate['status'];del gate;gc.collect();memory('mbpp_gate_after_release');save()
        guard('fresh breakpoint and controls',600)
        engine,initial=prepare_canvas(chat,prompts,seed);engine.until(config['breakpoint'])
        fresh=breakpoint_identity(engine,initial);write_json(args.output/'fresh_breakpoint_identity.json',fresh)
        if fresh!=read_json(args.output/'mbpp_gate/prefill_2_full_identity.json'):raise AssertionError('New breakpoint differs from fresh-prefill gate')
        for position in (config['source'],config['target']):engine._editable(focus,position)
        anchor_rows=np.asarray(engine.state.sc_logits[focus,[config['source'],config['target']],config['tokens'][0]])
        if not np.isfinite(anchor_rows).all():raise AssertionError('Nonfinite no-op anchor logits')
        result=run_controls(engine,initial,output=args.output/'controls',tokenizer=tokenizer,case_id=design['case_id'],seed=seed,focus=focus,
            source=config['source'],target=config['target'],tokens=config['tokens'],horizon=config['horizon'],mode=args.mode,
            native_events=args.output/'mbpp_gate/native_events.npz',memory=memory,guard=guard)
        report['controls']=result['status']
        memory('controls_saved_before_release',engine);release_engine(engine);engine=None;del initial;gc.collect();memory('worker_after_release')
        report['artifacts']={str(p.relative_to(args.output)):sha256(p) for p in sorted(args.output.rglob('*')) if p.is_file() and p.name!='worker.json'}
        report['status']='passed';return 0
    except BaseException as error:
        report.update(status='walltime_deferred' if isinstance(error,TimeLimit) else 'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            error=repr(error),traceback=traceback.format_exc())
        print('REPRO_WORKER_STOP',report['status'],repr(error),flush=True)
        return 3 if isinstance(error,TimeLimit) else 130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        report['ended_utc']=utc();save();signal.signal(signal.SIGTERM,previous_handler)

def supervise(args):
    args.output.mkdir(parents=True,exist_ok=False)
    frozen,config=verify_frozen(args.freeze)
    report=dict(status='running',started_utc=utc(),job_id=os.environ.get('SLURM_JOB_ID'),processes=[],source_sha256=frozen['source_sha256'])
    def save():write_json(args.output/'supervisor.json',report)
    save()
    def run(name,cmd,estimate):
        if remaining(config,scheduler())<estimate+120:
            report['status']='walltime_deferred';save();return 3
        record=dict(name=name,command=cmd,status='running',started_utc=utc());report['processes'].append(record);save()
        out=args.output/(name+'.out');err=args.output/(name+'.err')
        with out.open('x') as stdout,err.open('x') as stderr:
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=stdout,stderr=stderr);record['pid']=child.pid;save()
            prior=signal.signal(signal.SIGTERM,lambda signum,frame:child.terminate())
            try:
                code=child.wait(timeout=max(1,remaining(config,scheduler())-60))
            except subprocess.TimeoutExpired:
                child.terminate()
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                code=3;record['deadline_terminated']=True
            finally:signal.signal(signal.SIGTERM,prior)
        record.update(status='passed' if code==0 else 'walltime_deferred' if code==3 else 'failed',exit_code=code,ended_utc=utc(),stdout=str(out),stderr=str(err));save()
        print('REPRO_PROCESS_END',name,code,flush=True)
        return code
    try:
        loading=args.output/'loading'
        code=run('loading',[sys.executable,'-u','-m','exp_code.positional_intervention.check_loading','--config',str(ROOT/config['pilot_config']),
                 '--minimum-gpu-mib','75000','--output',str(loading)],1020)
        if code:report['status']='walltime_deferred' if code==3 else 'failed';return code
        lr=read_json(loading/'loading_validation.json');reference=read_json(ROOT/config['reference_loading'])
        validate_loading_reference(lr,reference)
        for key in ('python','executable','dependencies','flags','module_origins'):
            if lr['environment'][key]!=frozen['environment'][key]:raise ValueError('Loading environment mismatch: '+key)
        report['assigned_gpu']=lr['hardware']['nvidia_smi'];save()
        completed=[]
        for index in range(1,config['processes']+1):
            name=f'process_{index}';folder=args.output/name
            cmd=[sys.executable,'-u','-m','exp_code.positional_intervention.run_reproducibility','--worker','--freeze',str(args.freeze.resolve()),
                '--output',str(folder.resolve()),'--loading',str((loading/'loading_validation.json').resolve()),'--mode','primary','--index',str(index)]
            code=run(name,cmd,config['worker_admission_seconds'])
            if code:report['status']='walltime_deferred' if code==3 else 'failed';return code
            completed.append(folder)
        from .analyze_reproducibility import compare_runs
        comparison=compare_runs(completed,args.output/'comparison')
        report['comparison']=comparison;report['primary_status']='complete';save()
        # Cross-process drift is a diagnostic result, not failure of the within-process controls.
        if config['optional_order_check'] and remaining(config,scheduler())>=config['worker_admission_seconds']+120:
            name='order_check';folder=args.output/name
            cmd=[sys.executable,'-u','-m','exp_code.positional_intervention.run_reproducibility','--worker','--freeze',str(args.freeze.resolve()),
                '--output',str(folder.resolve()),'--loading',str((loading/'loading_validation.json').resolve()),'--mode','order','--index','4']
            code=run(name,cmd,config['worker_admission_seconds'])
            report['optional_order_status']='passed' if code==0 else 'incomplete'
            if code:report['status']='walltime_deferred' if code==3 else 'failed';return code
        else:report['optional_order_status']='not_admitted_insufficient_time'
        report['status']='complete';return 0
    except BaseException as error:
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:report['ended_utc']=utc();save()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze-design',type=Path);p.add_argument('--freeze',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');p.add_argument('--loading',type=Path)
    p.add_argument('--mode',choices=('primary','order'),default='primary');p.add_argument('--index',type=int,default=0)
    a=p.parse_args()
    if a.freeze_design:freeze(a.freeze_design,a.output);return 0
    if not a.freeze:p.error('--freeze required')
    return worker(a) if a.worker else supervise(a)
if __name__=='__main__':raise SystemExit(main())
