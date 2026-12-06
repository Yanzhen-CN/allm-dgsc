"""Explicit hardware migration for the two frozen unfinished pilot items.

Only orchestration changes. A separate process proves native loading and
generation before either scientific worker; every worker retains all gates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from .analyze import read_json, write_json, sha256
from .run_batch import ROOT, command, compatible_identity

ITEMS = ('t2_quote_full', 't2_return_full')


def source_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_plan(policy, old, items, sources):
    require(policy['schema'] == 1, 'Unknown hardware policy schema')
    require(policy['prior_collection_identity_sha256'] == old['collection_identity_sha256'],
            'Foreign prior collection identity')
    require(tuple(policy['recovery_items']) == ITEMS, 'Only the two full-dose items may run')
    require(policy['target_gpu_name_pattern'] == r'^NVIDIA H100(?: |$)' and
            policy['minimum_gpu_mib'] >= 75000, 'Unreviewed GPU target or capacity floor')
    require(policy['source_sha256'] == source_digest(sources), 'Prepared source identity changed')
    require(items['t4_quote_half']['status'] == 'skipped', 'Original quote skip must remain')
    require(all(items[k]['status'] == 'complete' for k in
                ('t2_quote_half', 't2_return_half', 't4_return_half')), 'Incomplete prior half-dose evidence')
    pending = {k for k, v in items.items() if v['status'] not in ('complete', 'skipped')}
    require(pending == set(ITEMS), 'Recovery selection differs from the two unfinished full doses')


def validate_loading(policy, old, old_identity, base, report_path, job_id, native_reference):
    """Require a successful full native load/generation in this allocation."""
    report_path = Path(report_path).resolve()
    report = read_json(report_path)
    require(report.get('status') == 'passed' and report.get('load_passed') is True and
            report.get('generation_passed') is True, 'Loading/native generation did not pass')
    require(job_id is not None and report['hardware']['allocation']['job_id'] == str(job_id),
            'Loading validation belongs to a different allocation')
    require(report['hardware']['default_backend'] == 'gpu' and
            len(report['hardware']['devices']) == 1 and report['hardware']['cpu_devices'],
            'Validation did not use one default GPU with CPU callbacks')
    require(report['config_sha256'] == base['design_file_sha256'], 'Loading used a different design')
    for key in ('python', 'executable', 'dependencies', 'flags', 'module_origins'):
        require(report['environment'][key] == base[key], 'Loading environment differs: '+key)
    require(report['checkpoint_identity'] == old_identity['checkpoint'], 'Different checkpoint/tokenizer')
    require(report['hardware']['effective_jax_config'] == old_identity['effective_jax_config'],
            'Changed effective JAX settings')
    identity = compatible_identity(base, report['hardware'], report['checkpoint_identity'])
    require(len(identity['gpu']) == 1, 'Expected one validated GPU')
    gpu = identity['gpu'][0]
    require(re.search(policy['target_gpu_name_pattern'], gpu['name']) is not None,
            'GPU is outside the reviewed hardware family')
    physical = report['physical_memory_bytes']
    require(physical == int(float(gpu['memory'].split()[0])*2**20), 'Inconsistent physical memory')
    require(physical >= policy['minimum_gpu_mib']*2**20, 'Insufficient physical GPU capacity')
    restore = report['weight_memory']['total_restore_bytes']
    require(restore < physical and restore < report['memory_before_restore']['bytes_limit'],
            'Restored weights exceed physical or allocator capacity')
    require(report['actual_parameter_dtypes'] == ['bfloat16'] and
            report['actual_parameter_bytes'] == report['weight_memory']['retained_text_bytes'],
            'Native precision or restored parameter count changed')
    require(report['weight_load_attempts'] == 1 and
            report['parameter_arrays'] == report['unique_parameter_array_objects'],
            'Unexpected duplicate parameter allocations')
    g = report['generation']
    d = base['design']
    require((g['case_id'], g['focus'], g['seed'], [c['id'] for c in g['batch']],
             g['max_new_tokens'], g['canvas_length'], g['max_denoising_steps']) ==
            (d['case_id'], d['expected_focus'], d['expected_seed'], d['expected_batch'],
             d['canvas_length'], d['canvas_length'], d['max_denoising_steps']),
            'Native smoke generation changed the frozen batch/seed/length/schedule')
    # Preserve exact rendered prompts, batch order and static sampler shape.
    reference = read_json(native_reference)
    require(reference['status'] == 'passed' and reference['checkpoint_identity'] == old_identity['checkpoint'],
            'Original native generation reference is invalid')
    for key in ('case_id', 'focus', 'seed', 'batch', 'rendered_prompts', 'max_new_tokens',
                'static_max_out_length', 'canvas_length', 'max_denoising_steps'):
        require(g[key] == reference['generation'][key], 'Native generation input changed: '+key)
    for name in ('native_tokens.npy', 'decoded_canvas.json'):
        require((report_path.parent/name).is_file(), 'Missing native generation artifact: '+name)
    import numpy as np
    tokens = np.load(report_path.parent/'native_tokens.npy', allow_pickle=False)
    require(tokens.ndim == 2 and tokens.shape[0] == len(d['expected_batch']) and
            tokens.shape[1] >= d['canvas_length'] and np.issubdtype(tokens.dtype, np.integer),
            'Invalid native generation token array')
    require(set(read_json(report_path.parent/'decoded_canvas.json')) == set(d['expected_batch']),
            'Native decode does not cover the original batch')
    return dict(policy=policy, prior_collection_identity_sha256=old['collection_identity_sha256'],
        previous_gpu=old_identity['gpu'], validated_gpu=identity['gpu'],
        assigned_nvidia_smi=report['hardware']['nvidia_smi'],
        assigned_gpu_memory=report['assigned_gpu_memory'],
        physical_memory_bytes=physical, allocator_limit=report['memory_before_restore']['bytes_limit'],
        loading_peak_memory=report['memory_after_generation'],
        loading_report=str(report_path), loading_report_sha256=sha256(report_path),
        original_native_generation_reference_sha256=sha256(native_reference),
        loading_artifacts={p.name: sha256(p) for p in sorted(report_path.parent.iterdir()) if p.is_file()},
        note='Hardware changed explicitly; old completed results keep their own baselines and identities. No cross-hardware numerical parity is claimed.')


def verify_assigned_gpu(migration):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    require(bool(visible), 'Missing allocated CUDA device selector')
    actual = command(['nvidia-smi', '--id='+visible,
        '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'])
    require(actual == migration['assigned_nvidia_smi'], 'Assigned GPU differs from loading validation')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/direction2_pilot.json')
    args = parser.parse_args(argv)
    from .recover_batch import prepare_recovery, main as recover
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(stage='preflight', job_id=os.environ.get('SLURM_JOB_ID'),
                  created_utc=datetime.now(timezone.utc).isoformat(), exit_code=None)
    def save():
        write_json(args.output/'workflow_status.json', status)
        print('HARDWARE_RECOVERY_STATUS', json.dumps(status), flush=True)
    save()
    try:
        old, items, changed, design, config, base = prepare_recovery(args.prior.resolve(), args.config)
        policy = read_json(args.policy)
        validate_plan(policy, old, items, base['source_files'])
        write_json(args.output/'frozen_hardware_policy.json', policy)
        write_json(args.output/'source_files.json', base['source_files'])
        write_json(args.output/'prior_validation.json', dict(items=items, reviewed_lifecycle_changes=changed))
        (args.output/'allocation.txt').write_text(command(['scontrol','show','job','-o',status['job_id']])+'\n')
        (args.output/'submission_script.sbatch').write_bytes((ROOT/'scripts/direction2_recover_h100.sbatch').read_bytes())
        status['stage'] = 'loading_and_native_generation'; save()
        loading = args.output/'loading'
        cmd = [sys.executable, '-u', '-m', 'exp_code.positional_intervention.check_loading',
               '--config', str(args.config.resolve()), '--minimum-gpu-mib', str(policy['minimum_gpu_mib']),
               '--output', str(loading.resolve())]
        with (args.output/'loading.out').open('x') as out, (args.output/'loading.err').open('x') as err:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err)
            status['loading_pid'] = child.pid; save()
            previous = signal.signal(signal.SIGTERM, lambda signum, frame: child.terminate())
            try: code = child.wait()
            finally: signal.signal(signal.SIGTERM, previous)
        require(code == 0, 'Loading/native generation failed; see loading.out and loading.err')
        status['stage'] = 'scientific_gates_and_full_doses'; save()
        code = recover(['--prior', str(args.prior.resolve()), '--output', str((args.output/'recovery').resolve()),
                        '--config', str(args.config.resolve()), '--hardware-policy', str(args.policy.resolve()),
                        '--loading-validation', str((loading/'loading_validation.json').resolve()),
                        '--quote-memory-policy', 'cleanup'])
        status.update(stage='complete' if code == 0 else 'incomplete', exit_code=code)
        return code
    except BaseException as error:
        status.update(stage='failed', exit_code=1, error=repr(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    raise SystemExit(main())
