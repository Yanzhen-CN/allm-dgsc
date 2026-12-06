"""Validate placement and run the unchanged native sampler on the assigned GPUs."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime
import gc
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

import numpy as np

from exp_code.common.debug_config import resolve_batch
from .analyze import read_json, require, sha256, write_json
from .check_loading import inspect_checkpoint
from .run_batch import ROOT, TimeLimit, checkpoint_identity, command, environment, scheduler
from .run_paired_quote import ENV_ID, utc


CONFIG = ROOT/'configs/direction2_viability.json'


def guard(operation, estimate):
    deadline = datetime.fromisoformat(read_json(CONFIG)['gpu_deadline']).timestamp()
    remaining = min(scheduler()['remaining_seconds'], deadline - time.time())
    if remaining < estimate + 90:
        raise TimeLimit(f'{operation} needs about {estimate}s plus saving time, {remaining:.0f}s available')
    return remaining


def assigned_devices(count):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    require(len(set(visible.split(','))) == count and visible, 'Unexpected CUDA_VISIBLE_DEVICES')
    # The scheduler's CUDA ordinal and the node's nvidia-smi index can differ.
    driver = ctypes.CDLL('libcuda.so.1')
    size = ctypes.c_int()
    require(driver.cuInit(0)==0 and driver.cuDeviceGetCount(ctypes.byref(size))==0 and size.value==count,
            'CUDA driver does not see exactly the assignment')
    uuids=[]
    for ordinal in range(count):
        device=ctypes.c_int()
        raw=(ctypes.c_ubyte*16)()
        require(driver.cuDeviceGet(ctypes.byref(device),ordinal)==0 and
                driver.cuDeviceGetUuid_v2(ctypes.byref(raw),device)==0,'Cannot identify visible CUDA ordinal')
        uuids.append('GPU-'+str(uuid.UUID(bytes=bytes(raw))))
    selectors = ['nvidia-smi', '--id=' + ','.join(uuids)]
    query = 'name,uuid,memory.total,memory.free,driver_version'
    rows = command(selectors + ['--query-gpu=' + query, '--format=csv,noheader,nounits']).splitlines()
    gpu = [dict(zip(query.split(','), [c.strip() for c in row.split(',')], strict=True)) for row in rows]
    require(len(gpu) == count and len({d['uuid'] for d in gpu}) == count, 'Cannot identify assigned GPUs')
    require(len({d['name'] for d in gpu}) == 1, 'Mixed GPU models')
    active = command(selectors + ['--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'])
    own={str(os.getpid())}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('NSpid:'):
            own.update(line.split()[1:])
    foreign=[line for line in active.splitlines() if line.split(',')[0].strip() in uuids
             and line.split(',')[1].strip() not in own]
    require(not foreign,'Assigned GPUs already have other compute processes: '+str(foreign))
    import jax
    devices = jax.devices()
    require(jax.default_backend() == 'gpu' and len(devices) == count and jax.devices('cpu')
            and {d.device_kind for d in devices} == {gpu[0]['name']}, 'GPU placement or CPU callback backend differs')
    return gpu, devices, active


@contextmanager
def native_model(folder, count):
    folder.mkdir(parents=True, exist_ok=False)
    config = read_json(CONFIG)
    old = ROOT/config['previous_study']
    ref = read_json(old/'job-14229213/loading/loading_validation.json')
    pilot = read_json(ROOT/config['pilot'])
    previous = read_json(ROOT/pilot['run_config'])
    record = dict(status='starting', started_utc=utc(), expected_devices=count, load_attempts=0)
    def save(stage):
        record['stage'] = stage
        write_json(folder/'loading.json', record)
        print('VIABILITY_MODEL', stage, flush=True)
    try:
        save('preflight')
        record['allocation'] = scheduler()
        record['environment'] = environment()
        require(all(record['environment'][k] == ref['environment'][k] for k in ENV_ID),
                'Python, dependencies, native module origins or allocator flags changed')
        import jax
        import dialog
        from kauldron import kd
        from exp_code.baselines.model_loading import load_model
        from exp_code.common.sc_sampler import SCSampler
        record['post_native_import_flags']=environment()['flags']
        require(all(record['post_native_import_flags'][k]==record['environment']['flags'][k]
                    for k in ('JAX_PLATFORMS','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION')),
                'Native imports changed a required JAX setting')
        save('device_assignment')
        gpu, devices, active = assigned_devices(count)
        record.update(gpus=gpu, default_backend=jax.default_backend(), cpu_devices=list(map(str,jax.devices('cpu'))),
                      compute_processes_at_preflight=active,allocator_limits=[d.memory_stats()['bytes_limit'] for d in devices])
        require(count in (1, 2), 'Unexpected shard count')
        if count == 1:
            require(devices[0].device_kind == 'NVIDIA H100 PCIe', 'Unexpected single-device model')
        else:
            require(devices[0].device_kind in ('NVIDIA L40S','NVIDIA RTX A6000'), 'Unreviewed two-GPU placement')
        checkpoint = Path(previous['checkpoint'])
        meta = inspect_checkpoint(checkpoint, folder)
        require(meta['total_restore_bytes'] < sum(record['allocator_limits']) and
                all(int(g['memory.free'])*2**20 > meta['total_restore_bytes']/count for g in gpu),
                'Insufficient free physical or allocator memory before restore')
        save('checkpoint_hash')
        guard('restore and native generation', 600)
        identity = checkpoint_identity(checkpoint)
        require(identity == ref['checkpoint_identity'], 'Checkpoint or tokenizer payload changed')
        write_json(folder/'checkpoint.json', identity)
        record['checkpoint_identity_file_sha256'] = sha256(folder/'checkpoint.json')
        with ExitStack() as stack:
            if count == 2:
                stack.enter_context(jax.set_mesh(kd.sharding.DEVICES_MESH))
            record['load_attempts'] = 1
            save('single_weight_load')
            model, params, tokenizer, sharding = load_model(checkpoint, count)
            jax.block_until_ready(params)
            leaves = jax.tree.leaves(params)
            logical = sum(x.nbytes for x in leaves)
            partitioned = sum(not x.is_fully_replicated for x in leaves)
            resident = {str(d):0 for d in devices}
            for x in leaves:
                for shard in x.addressable_shards:
                    resident[str(shard.device)] += shard.data.nbytes
            record.update(logical_parameter_bytes=logical, parameter_arrays=len(leaves),
                          parameter_dtypes=sorted({str(x.dtype) for x in leaves}),
                          partitioned_arrays=partitioned, resident_parameter_bytes=resident)
            require(logical == meta['retained_text_bytes'] == ref['actual_parameter_bytes'] and
                    len(leaves) == len({id(x) for x in leaves}) == ref['parameter_arrays'] and
                    record['parameter_dtypes'] == ['bfloat16'], 'Unexpected restored weights')
            require(all(resident.values()) and (count==1 or partitioned>0 and max(resident.values())<logical),
                    'Requested weight partitioning was not realized')
            del leaves
            chat = SCSampler(model=model, params=params, tokenizer=tokenizer, cache_length=previous['cache_length'],
                             max_out_length=previous['max_new_tokens'], canvas_length=pilot['canvas_length'],
                             max_denoising_steps=pilot['max_denoising_steps'])
            batch, focus, seed = resolve_batch(previous, config['primary_case'])
            prompts = [dialog.Conversation(dialog.User(c['prompt'])).as_text(format=tokenizer.FORMAT) for c in batch]
            require(prompts == ref['generation']['rendered_prompts'] and
                    (batch,focus,seed) == tuple(ref['generation'][k] for k in ('batch','focus','seed')), 'Foreign MBPP smoke batch')
            record.update(batch=[c['id'] for c in batch], focus=focus, seed=seed, rendered_prompts=prompts)
            save('native_generation')
            result = chat.sample(prompts, rng=seed, max_new_tokens=chat.canvas_length, return_state=True, sharding=sharding)
            jax.block_until_ready(result.tokens)
            jax.effects_barrier()
            tokens = np.asarray(result.tokens)
            require(tokens.shape[0]==4 and tokens.shape[1]>=256, 'Incomplete original batch generation')
            np.save(folder/'native_tokens.npy',tokens)
            write_json(folder/'decoded_canvas.json',{c['id']:tokenizer.decode(tokens[i,:256]) for i,c in enumerate(batch)})
            del result,tokens
            gc.collect()
            record.update(status='passed', after_generation=[d.memory_stats() for d in devices], ended_utc=utc())
            save('native_generation_passed')
            yield chat, previous, pilot, record
    except BaseException as error:
        if record.get('status') != 'passed':
            record.update(status='failed',error=repr(error),traceback=traceback.format_exc())
            save(record['stage'])
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', type=int, required=True)
    args=parser.parse_args()
    study=args.output.resolve().parents[1]
    job=os.environ['SLURM_JOB_ID']
    authorization=study/('continue-job-'+job+'.json')
    record=read_json(authorization) if authorization.exists() else {}
    # When time is tight, the first scientific worker itself runs this entire loader/generation
    # gate before GSM or MBPP collection, then keeps the successfully validated resident model.
    if record.get('validate_in_first_worker'):
        require(record.get('sequential_launcher_sha256') and record['job_id']==job and
                record['source_freeze_sha256']==sha256(study/'source_freeze.json') and
                record['plan_sha256']==sha256(study/'plan.json'),'Unverified admission to resident validation')
        write_json(args.output.parent/'validation_reference.json',
                   dict(mode='full native_model gate in primary_1',path='primary_1/loading/loading.json',
                        scope='Original weight bytes, sharding, assigned devices and full native MBPP generation before all scientific probes.'))
    else:
        with native_model(args.output, args.devices):
            pass
    if authorization.exists():
        record=read_json(authorization)
        require(record['job_id']==job and record['source_freeze_sha256']==sha256(study/'source_freeze.json') and
                record['plan_sha256']==sha256(study/'plan.json'),'Invalid in-allocation continuation')
        if 'sequential_launcher_sha256' in record:
            launcher=ROOT/'scripts/direction2_allocation_sequence.py'
            require(sha256(launcher)==record['sequential_launcher_sha256'],'Changed in-allocation launcher')
            entry=['scripts.direction2_allocation_sequence']
        else:
            entry=['exp_code.positional_intervention.run_viability','--action','science']
        os.execv(sys.executable,[sys.executable,'-u','-m',*entry,'--study',str(study),'--devices',str(args.devices)])
