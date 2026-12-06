"""Fixed-H100 prefill/first-step diagnostic; one weight load per fresh process."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

from .analyze import read_json,write_json,sha256
from .run_batch import ROOT,environment,preflight_gpu,scheduler,checkpoint_identity,validate_design,TimeLimit
from .run_reproducibility import utc,remaining,check_config,freeze,verify_frozen,validate_loading_reference


def check_early_config(config):
    design,previous=check_config(config)
    if (config['protocol'],config['capture_steps'],config['capture_positions'],config['hash_chunk_bytes'],config['optional_order_check'])!=(
            'direction2-first-step-v1',[0,1,2],[20,42,43],8*1024*1024,False):
        raise ValueError('Early diagnostic differs from frozen scope')
    return design,previous


def worker(args):
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',mode='primary',index=args.index,started_utc=utc(),pid=os.getpid(),weight_load_attempts=0)
    def save():write_json(args.output/'worker.json',report)
    save()
    def terminated(signum,frame):raise KeyboardInterrupt('Termination requested; preserve diagnostics')
    prior=signal.signal(signal.SIGTERM,terminated)
    try:
        frozen,config=verify_frozen(args.freeze);design,previous=check_early_config(config)
        report.update(source_sha256=frozen['source_sha256'],environment=environment());save()
        hardware=preflight_gpu();report['hardware']=hardware;save()
        loading=read_json(args.loading)
        validate_loading_reference(loading,read_json(ROOT/config['reference_loading']))
        if loading['hardware']['allocation']['job_id']!=os.environ.get('SLURM_JOB_ID'):
            raise ValueError('Foreign loading allocation')
        if hardware['nvidia_smi']!=loading['hardware']['nvidia_smi'] or hardware['effective_jax_config']!=loading['hardware']['effective_jax_config']:
            raise ValueError('Physical GPU or JAX settings changed')
        def guard(operation,estimate):
            available=remaining(config,scheduler())
            report['last_admission']=dict(operation=operation,remaining_seconds=available,estimate_seconds=estimate,save_margin_seconds=120);save()
            if available<estimate+120:raise TimeLimit('Insufficient allocation time: '+operation)
        guard('load and required gates',config['worker_admission_seconds'])
        import jax
        import numpy as np
        import dialog
        from .check_loading import require_capacity
        from .memory_audit import MemoryAudit,release_engine
        from .batch_gates import verify_mbpp,breakpoint_identity,tree_identity
        from .early_capture import tree_hash,run_early_controls,capture_compilation
        from .repro_controls import run_controls
        from exp_code.baselines.model_loading import load_model
        from exp_code.common.sc_sampler import SCSampler
        from exp_code.semantic_intervention.debug_console import verify_checkpoint,prepare_canvas
        memory=MemoryAudit(args.output/'memory.jsonl')
        require_capacity(loading['weight_memory'],loading['physical_memory_bytes'],jax.devices()[0].memory_stats()['bytes_limit'])
        identity=checkpoint_identity(previous['checkpoint'],lambda op,value:print(op,json.dumps(value),flush=True))
        if identity!=loading['checkpoint_identity']:raise ValueError('Checkpoint/tokenizer identity changed')
        write_json(args.output/'checkpoint_identity.json',identity)
        write_json(args.output/'compilation_settings.json',dict(
            jax={k:v for k,v in jax.config.values.items() if any(x in k for x in ('compil','cache','matmul','prng','x64','shardy'))},
            environment={k:v for k,v in os.environ.items() if k.startswith(('JAX_','XLA_','CUBLAS_')) or k in (
                'CUDA_VISIBLE_DEVICES','CUDA_MODULE_LOADING','NVIDIA_TF32_OVERRIDE','PYTHONHASHSEED')},
            changed_settings=False))
        guard('weight load and gates',config['worker_admission_seconds'])
        print('EARLY_SINGLE_WEIGHT_LOAD_START',args.index,flush=True)
        report['weight_load_attempts']=1;save()
        model,params,tokenizer,_=load_model(Path(previous['checkpoint']),1)
        jax.block_until_ready(params);leaves=jax.tree.leaves(params)
        parameter_bytes=sum(a.size*a.dtype.itemsize for a in leaves)
        if parameter_bytes!=loading['actual_parameter_bytes'] or len(leaves)!=len({id(a) for a in leaves}) or {str(a.dtype) for a in leaves}!={'bfloat16'}:
            raise AssertionError('Changed weight precision, byte count or duplicate arrays')
        report.update(parameter_bytes=parameter_bytes,parameter_arrays=len(leaves));del leaves;save()
        memory('model_loaded')
        weights=args.output/'weights';weights.mkdir()
        def hash_progress(index,total,path):
            if index%25==0 or index==total:
                write_json(weights/'progress.json',dict(status='running',completed_leaves=index,total_leaves=total,last_path=path))
                print('RESTORED_WEIGHT_HASH',index,total,flush=True)
                guard('remaining restored weight hash and gates',600)
        restored=tree_hash(params,config['hash_chunk_bytes'],hash_progress)
        write_json(weights/'identity.json',restored);del restored
        write_json(weights/'progress.json',dict(status='complete',parameter_bytes=parameter_bytes,
            host_chunk_bound_bytes=config['hash_chunk_bytes'],weights_copied_to_disk=False))
        report['restored_weights_sha256']=sha256(weights/'identity.json');save();memory('restored_weights_hashed')
        chat=SCSampler(model=model,params=params,tokenizer=tokenizer,cache_length=previous['cache_length'],
            max_out_length=previous['max_new_tokens'],canvas_length=design['canvas_length'],max_denoising_steps=design['max_denoising_steps'])
        batch,focus,seed=validate_design(design,previous)
        prompts=[dialog.Conversation(dialog.User(c['prompt'])).as_text(format=tokenizer.FORMAT) for c in batch]
        if prompts!=loading['generation']['rendered_prompts']:raise AssertionError('Rendered prompts changed')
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
        guard('fresh prefill and early neutrality controls',600)
        engine,initial=prepare_canvas(chat,prompts,seed)
        early=run_early_controls(engine,initial,output=args.output/'early',positions=config['capture_positions'],focus=focus,
            native_events=args.output/'mbpp_gate/native_events.npz',
            expected_step2=read_json(args.output/'mbpp_gate/prefill_2_full_identity.json'),
            guard=guard,memory=memory,chunk_bytes=config['hash_chunk_bytes'])
        report['early_controls']=early['status'];del early;save()
        # Recompute from the restored original prefill/RNG, never from CSV data.
        engine.until(2)
        fresh=breakpoint_identity(engine,initial);write_json(args.output/'fresh_breakpoint_identity.json',fresh)
        if fresh!=read_json(args.output/'mbpp_gate/prefill_2_full_identity.json'):
            raise AssertionError('Post-observation breakpoint differs from MBPP gate')
        result=run_controls(engine,initial,output=args.output/'controls',tokenizer=tokenizer,case_id=design['case_id'],seed=seed,focus=focus,
            source=config['source'],target=config['target'],tokens=config['tokens'],horizon=config['horizon'],mode='primary',
            native_events=args.output/'mbpp_gate/native_events.npz',memory=memory,guard=guard)
        report['controls']=result['status'];save()
        guard('post-collection compiler inspection',120)
        report['compiler_inspection']=capture_compilation(engine,args.output/'compiler')['status'];save()
        memory('all_controls_saved',engine);release_engine(engine);del engine,initial;gc.collect();memory('worker_after_release')
        report['artifacts']={str(p.relative_to(args.output)):sha256(p) for p in sorted(args.output.rglob('*')) if p.is_file() and p.name!='worker.json'}
        report['status']='passed';return 0
    except BaseException as error:
        report.update(status='walltime_deferred' if isinstance(error,TimeLimit) else 'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            error=repr(error),traceback=traceback.format_exc())
        print('EARLY_WORKER_STOP',report['status'],repr(error),flush=True)
        return 3 if isinstance(error,TimeLimit) else 130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        report['ended_utc']=utc();save();signal.signal(signal.SIGTERM,prior)


def supervise(args):
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',started_utc=utc(),job_id=os.environ.get('SLURM_JOB_ID'),processes=[])
    def save():write_json(args.output/'supervisor.json',report)
    save()
    try:
        frozen,config=verify_frozen(args.freeze);check_early_config(config)
        report['source_sha256']=frozen['source_sha256'];save()
        def run(name,cmd,estimate):
            if remaining(config,scheduler())<estimate+120:return 3
            record=dict(name=name,command=cmd,status='running',started_utc=utc());report['processes'].append(record);save()
            out=args.output/(name+'.out');err=args.output/(name+'.err')
            with out.open('x') as stdout,err.open('x') as stderr:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=stdout,stderr=stderr);record['pid']=child.pid;save()
                prior=signal.signal(signal.SIGTERM,lambda signum,frame:child.terminate())
                try:code=child.wait(timeout=max(1,remaining(config,scheduler())-60))
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    code=3;record['deadline_terminated']=True
                finally:signal.signal(signal.SIGTERM,prior)
            record.update(status='passed' if code==0 else 'walltime_deferred' if code==3 else 'failed',exit_code=code,
                ended_utc=utc(),stdout=str(out),stderr=str(err));save()
            print('EARLY_PROCESS_END',name,code,flush=True)
            return code
        loading=args.output/'loading'
        code=run('loading',[sys.executable,'-u','-m','exp_code.positional_intervention.check_loading','--config',str(ROOT/config['pilot_config']),
            '--minimum-gpu-mib','75000','--output',str(loading)],1020)
        if code:report['status']='walltime_deferred' if code==3 else 'failed';return code
        lr=read_json(loading/'loading_validation.json');validate_loading_reference(lr,read_json(ROOT/config['reference_loading']))
        for key in ('python','executable','dependencies','flags','module_origins'):
            if lr['environment'][key]!=frozen['environment'][key]:raise ValueError('Loading environment mismatch: '+key)
        report['assigned_gpu']=lr['hardware']['nvidia_smi'];save()
        for index in range(1,4):
            name=f'process_{index}'
            cmd=[sys.executable,'-u','-m','exp_code.positional_intervention.run_early_repro','--worker','--freeze',str(args.freeze.resolve()),
                '--output',str((args.output/name).resolve()),'--loading',str((loading/'loading_validation.json').resolve()),'--index',str(index)]
            code=run(name,cmd,config['worker_admission_seconds'])
            if code:report['status']='walltime_deferred' if code==3 else 'failed';return code
        report.update(status='complete',primary_status='complete',optional_order_status='not_in_this_protocol');return 0
    except BaseException as error:
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:report['ended_utc']=utc();save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze-design',type=Path);p.add_argument('--freeze',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true')
    p.add_argument('--loading',type=Path);p.add_argument('--index',type=int,default=0)
    args=p.parse_args()
    if args.freeze_design:
        check_early_config(read_json(args.freeze_design));freeze(args.freeze_design,args.output);return 0
    if not args.freeze:p.error('--freeze required')
    return worker(args) if args.worker else supervise(args)

if __name__=='__main__':raise SystemExit(main())
