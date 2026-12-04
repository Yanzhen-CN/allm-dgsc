"""Freeze and run three paired quote probes using the original positional worker."""

import argparse
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

import numpy as np

from exp_code.baselines.data import digest, make_case
from exp_code.common.debug_config import resolve_batch
from .analyze import read_json, require, sha256, write_json
from .hardware_recovery import verify_assigned_gpu
from .paired_quote import decision, paired_measurements, save_summary
from .run_batch import (
    ROOT, TimeLimit, command, completed_valid, environment, probe_request, scheduler, source_files, validate_design,
)
from .run_reproducibility import validate_loading_reference


ITEM = 't2_quote_full'
CONFIG = ROOT / 'configs/direction2_paired_quote.json'
ENV_ID = ('python', 'executable', 'module_origins', 'dependencies', 'flags')
MODULE = 'exp_code.positional_intervention.run_paired_quote'
SAVE_SECONDS = 180


def utc():
    return datetime.now(timezone.utc).isoformat()


def conditional_inputs(config, original):
    policy = config['holdout']
    with urllib.request.urlopen(policy['source'], timeout=30) as response:
        data = response.read()
    require(hashlib.sha256(data).hexdigest() == policy['source_sha256'], 'Conditional public dataset bytes changed')
    rows = [r for r in json.loads(data) if 11 <= r['task_id'] <= 510]
    order = list(range(len(rows)))
    random.Random(policy['selection_seed']).shuffle(order)
    def batch(index):
        return [make_case('mbpp', rows[i], i) for i in order[4*index:4*index+4]]
    index = policy['batch_index']
    require(batch(index - 1) == original['plans']['mbpp']['cases'], 'Original ordered prompts do not match')
    cases = batch(index)
    require([c['id'] for c in cases] == policy['expected_batch'], 'Unexpected next batch')
    compact = {**original, 'plans': {**original['plans'], 'mbpp': {
        **original['plans']['mbpp'], 'batch_index_offset': index, 'cases': cases}}}
    for focus in policy['focus_indices']:
        require(resolve_batch(compact, cases[focus]['id']) == (cases, focus, policy['seed']),
                'Conditional batch identity changed')
    return cases


def freeze(root):
    path = root / 'frozen.json'
    if path.exists() or (root / 'source.tar.gz').exists():
        raise FileExistsError('This study already has a freeze or archive')
    config = read_json(CONFIG)
    design = read_json(ROOT / config['pilot'])
    original = read_json(ROOT / design['run_config'])
    validate_design(design, original)
    require(config['item'] == ITEM and config['processes'] == 3, 'Unexpected replication design')
    source = source_files()
    previous = read_json(ROOT / config['previous_freeze'])
    require(all(source.get(k) == v for k, v in previous['source_files'].items()), 'Previous scientific source changed')
    reference = read_json(ROOT / config['reference_loading'])
    env = environment()
    require(all(env[k] == reference['environment'][k] for k in ENV_ID), 'Environment differs from H100 reference')
    extra = [str(CONFIG.relative_to(ROOT)), config['pilot'], design['run_config'], config['launcher']]
    frozen = dict(created_utc=utc(), config=config, pilot=design, run_config=original, source=source,
                  source_sha256=digest(source), files={f: sha256(ROOT / f) for f in extra},
                  environment={k: env[k] for k in ENV_ID},
                  reference_loading_sha256=sha256(ROOT / config['reference_loading']),
                  conditional_cases=conditional_inputs(config, original))
    with tarfile.open(root / 'source.tar.gz', 'x:gz') as archive:
        for name in sorted(source.keys() | frozen['files'].keys()):
            archive.add(ROOT / name, arcname=name)
    write_json(path, frozen)
    checksum = sha256(path)
    (root / 'frozen.sha256').write_text(checksum + '\n')
    print('FROZEN', path, checksum, flush=True)


def verified_freeze(root):
    path = root / 'frozen.json'
    require(sha256(path) == (root / 'frozen.sha256').read_text().strip(), 'Frozen design checksum changed')
    frozen = read_json(path)
    require(source_files() == frozen['source'], 'Frozen source bytes changed')
    require(all(sha256(ROOT / k) == v for k, v in frozen['files'].items()), 'Frozen config or launcher changed')
    require(sha256(ROOT / frozen['config']['reference_loading']) == frozen['reference_loading_sha256'],
            'Historical loading reference changed')
    current = environment()
    require(all(current[k] == v for k, v in frozen['environment'].items()), 'Worker environment differs from freeze')
    return frozen


def check_loading(run, frozen, job_id):
    path = run / 'loading/loading_validation.json'
    report = read_json(path)
    reference = read_json(ROOT / frozen['config']['reference_loading'])
    validate_loading_reference(report, reference)
    hardware = report['hardware']
    require(hardware['allocation']['job_id'] == job_id and hardware['default_backend'] == 'gpu'
            and hardware['cpu_devices'] and len(hardware['devices']) == 1, 'Invalid loading allocation')
    require(report['load_passed'] and report['weight_load_attempts'] == 1
            and report['actual_parameter_dtypes'] == ['bfloat16']
            and report['actual_parameter_bytes'] == reference['actual_parameter_bytes']
            and report['parameter_arrays'] == report['unique_parameter_array_objects'] == reference['parameter_arrays'],
            'Restored weight identity, precision or count differs')
    require(hardware['effective_jax_config'] == reference['hardware']['effective_jax_config']
            and all(report['environment'][k] == v for k, v in frozen['environment'].items()),
            'Loading runtime settings differ')
    require(report['physical_memory_bytes'] >= 75000 * 2**20 and
            report['weight_memory']['total_restore_bytes'] < report['memory_before_restore']['bytes_limit'],
            'Insufficient device memory')
    require(report['config_sha256'] == frozen['files'][frozen['config']['pilot']], 'Loading used a different pilot')
    tokens = np.load(path.parent / 'native_tokens.npy', mmap_mode='r', allow_pickle=False)
    require(tokens.ndim == 2 and tokens.shape[0] == 4 and tokens.shape[1] >= 256
            and set(read_json(path.parent / 'decoded_canvas.json')) == set(frozen['pilot']['expected_batch']),
            'Incomplete native generation artifacts')
    return report


def validate_eligibility(record, gate_dir, focus):
    from .position_math import probabilities
    with np.load(gate_dir / 'prefill_2_watched_rows.npz', allow_pickle=False) as saved:
        p = probabilities(saved['sc_logits'][[42-36, 43-36]])[:, 12234]
        canvas = saved['canvas'][focus, [42, 43]].tolist()
        active = not bool(saved['done'][focus])
        finite = bool(np.isfinite(saved['sc_logits'][[42-36, 43-36], 12234]).all())
    step = read_json(gate_dir / 'prefill_2_full_identity.json')['step']
    expected = bool(step == 2 and active and finite and np.all(p >= .01))
    require(record['eligible'] == expected and record['active'] == active
            and record['finite_anchor_logits'] == finite and record['canvas_token_ids'] == canvas
            and record['completed_step'] == step and record['requested_step'] == 2
            and record['thresholds'] == {'source_min': .01, 'target_min': .01}
            and np.allclose(record['anchor_probabilities'], p, rtol=1e-12, atol=1e-15),
            'Eligibility disagrees with the saved fresh prefill')
    require(record['eligible'] or record['reasons'] or not active, 'Missing skip reason')


def validate_block(folder, frozen, loading):
    manifest = read_json(folder / 'manifest.json')
    require(manifest['status'] == 'complete' and len(manifest['attempts']) == 1
            and manifest['execution_options'] == {'items': [ITEM], 'memory_policy': 'cleanup'},
            'Expected exactly one fresh single-item worker')
    attempt = manifest['attempts'][0]
    base = manifest['base_identity']
    design = frozen['pilot']
    item = next(i for i in design['items'] if i['id'] == ITEM)
    require(base['source_files'] == frozen['source'] and base['design'] == design and base['run_config'] == frozen['run_config']
            and all(base[k] == v for k, v in frozen['environment'].items()), 'Worker identity differs from freeze')
    require(attempt['status'] == 'complete' and sum(p['operation'] == 'SINGLE_WEIGHT_LOAD_START' for p in attempt['progress']) == 1,
            'Missing single-load worker completion')
    hardware = attempt['hardware']
    for key in ('nvidia_smi', 'effective_jax_config', 'default_backend', 'device_kinds'):
        require(hardware[key] == loading['hardware'][key], 'Worker device mismatch: ' + key)
    require(hardware['allocation']['job_id'] == loading['hardware']['allocation']['job_id'], 'Foreign allocation')
    attempt_dir = folder / attempt['path']
    require(read_json(attempt_dir / 'identity.json')['checkpoint'] == loading['checkpoint_identity'], 'Different checkpoint')
    case = read_json(attempt_dir / 'case.json')
    require(all(case[k] == loading['generation'][k] for k in ('batch', 'rendered_prompts', 'focus', 'seed', 'case_id')),
            'Different case, batch, prompts or seed')
    record = manifest['items'][ITEM]
    item_dir = attempt_dir / 'items' / ITEM
    require(record['attempt'] == attempt['id'] and record['design'] == item and record['status'] in ('complete', 'skipped'),
            'Missing completed probe or recorded skip')
    gate_dir = attempt_dir / 'mbpp_gate'
    mbpp = read_json(gate_dir / 'gate.json')
    require(read_json(attempt_dir / 'native_gate/checkpoint_gate.json')['passed'] and mbpp['status'] == 'passed'
            and mbpp['checks'] and all(mbpp['checks'].values()), 'Native or matched MBPP gate failed')
    require(read_json(item_dir / 'fresh_t2_identity.json') == read_json(item_dir / 'breakpoint_identity.json')
            == read_json(gate_dir / 'prefill_2_full_identity.json') == read_json(gate_dir / 'prefill_1_full_identity.json')
            and read_json(item_dir / 'baseline_native_trace_differences.json') == [], 'Fresh breakpoint mismatch')
    eligible = read_json(item_dir / 'eligibility.json')
    require(eligible == record['eligibility'], 'Conflicting eligibility records')
    validate_eligibility(eligible, gate_dir, case['focus'])
    evidence = dict(status=record['status'], eligibility=eligible, path=str(folder), manifest_sha256=sha256(folder / 'manifest.json'),
                    breakpoint_sha256=sha256(item_dir / 'breakpoint_identity.json'), native_focus_stop=mbpp['focus_stop_step'],
                    gate_hashes={str(p.relative_to(folder)): sha256(p) for p in (
                        attempt_dir/'native_gate/checkpoint_gate.json', gate_dir/'gate.json', gate_dir/'native_events.npz',
                        gate_dir/'prefill_2_watched_rows.npz', item_dir/'eligibility.json')})
    if eligible['eligible']:
        require(completed_valid(folder, record, manifest['collection_identity_sha256'], probe_request(design, item)),
                'Probe identity, completeness or control checks failed')
        evidence.update(paired_measurements(folder / record['probe_path'], gate_dir, folder / 'paired',
                                            frozen['config']['primary_measurement']))
    else:
        require(record['status'] == 'skipped' and not (item_dir/'probe').exists(), 'Invalid skip or unexpected intervention')
    return evidence


def ensure_time(operation, estimate):
    seconds = scheduler()['remaining_seconds']
    if seconds < estimate + SAVE_SECONDS:
        raise TimeLimit(f'{operation} needs about {estimate}s plus saving time, with {seconds:.0f}s available')
    return seconds


def child_process(run, name, arguments, estimate):
    seconds = ensure_time(name, estimate)
    with (run / (name + '.out')).open('x') as out, (run / (name + '.err')).open('x') as err:
        child = subprocess.Popen([sys.executable, '-u', '-m', *arguments], cwd=ROOT, stdout=out, stderr=err)
        try:
            code = child.wait(timeout=max(1, seconds - SAVE_SECONDS))
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if code == 3:
        raise TimeLimit(f'{name} deferred at an allocation-time check')
    if code:
        raise RuntimeError(f'{name} exited {code}. See {run / (name + ".out")} and its .err file')


def run_study(root):
    job_id = os.environ['SLURM_JOB_ID']
    run = root / ('job-' + job_id)
    run.mkdir()
    state = dict(job_id=job_id, started_utc=utc(), stage='preflight', decision='incomplete',
                 primary={f'process_{i}': {'status': 'pending'} for i in range(1, 4)},
                 holdout={'status': 'conditional'})
    def save():
        state['updated_utc'] = utc()
        save_summary(run, state)
        print('PAIRED_QUOTE', state['stage'], {k: v['status'] for k, v in state['primary'].items()}, flush=True)
    def terminate(signum, frame):
        raise KeyboardInterrupt('Allocation sent SIGTERM')
    previous = signal.signal(signal.SIGTERM, terminate)
    current = None
    try:
        save()
        frozen = verified_freeze(root)
        config = frozen['config']
        pilot = str(ROOT / config['pilot'])
        state.update(stage='loading_and_native_generation', frozen_sha256=sha256(root / 'frozen.json'))
        save()
        child_process(run, 'loading', ['exp_code.positional_intervention.check_loading', '--config', pilot,
                                      '--minimum-gpu-mib', '75000', '--output', str(run/'loading')], 1020)
        loading = check_loading(run, frozen, job_id)
        state['hardware'] = loading['hardware']['nvidia_smi']
        state['loading_validation_sha256'] = sha256(run/'loading/loading_validation.json')
        estimate = 1800
        for name in state['primary']:
            current = name
            verified_freeze(root)
            verify_assigned_gpu({'assigned_nvidia_smi': state['hardware']})
            ensure_time(name, estimate)
            state['stage'] = name
            state['primary'][name] = {'status': 'running', 'started_utc': utc()}
            save()
            started = time.monotonic()
            child_process(run, name, ['exp_code.positional_intervention.run_batch', '--config', pilot,
                                     '--output', str(run/name), '--memory-policy', 'cleanup', '--items', ITEM], estimate)
            state['primary'][name] = validate_block(run/name, frozen, loading)
            estimate = max(estimate, int(1.3 * (time.monotonic() - started)))
            current = None
            save()
        state['decision'] = decision(list(state['primary'].values()))
        state['stage'] = 'primary_complete'
        state['holdout']['status'] = 'pending' if state['decision'] == 'recurred' else 'not_triggered'
        save()
        if state['decision'] == 'recurred':
            ensure_time('two conditional prompts', 2100)
            state['stage'] = 'conditional_prompts'
            state['holdout']['status'] = 'running'
            save()
            child_process(run, 'holdout', [MODULE, 'holdout', '--study', str(root)], 2100)
            state['holdout'] = read_json(run/'holdout/worker.json')
            require(state['holdout']['status'] == 'complete', 'Conditional worker incomplete')
        state['stage'] = 'complete'
        return 0
    except BaseException as error:
        deferred = isinstance(error, (TimeLimit, subprocess.TimeoutExpired))
        stage = 'walltime_deferred' if deferred else 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        state.update(stage=stage, error=repr(error))
        if current:
            state['primary'][current]['status'] = stage
        elif state['decision'] == 'recurred' and state['holdout']['status'] in ('pending', 'running'):
            if (run/'holdout/worker.json').exists():
                state['holdout'] = read_json(run/'holdout/worker.json')
            state['holdout']['status'] = stage
        write_json(run/'failure.json', dict(error=repr(error), traceback=traceback.format_exc()))
        return 3 if deferred else 1
    finally:
        state['ended_utc'] = utc()
        save()
        signal.signal(signal.SIGTERM, previous)


def submit(root):
    """Serialize queue reconciliation and submission. A saved submission is idempotent."""
    with (ROOT/'outputs/.direction2-submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root/'submission.json').exists():
            prior = read_json(root/'submission.json')
            print(prior, flush=True)
            require(prior['status'] == 'submitted', 'Prior submission needs scheduler reconciliation')
            return
        frozen = verified_freeze(root)
        query = command(['squeue', '-u', getpass.getuser(), '-h', '-o', '%i|%j|%T|%R'])
        matches = []
        for line in query.splitlines():
            jid, name, *_ = line.split('|')
            info = command(['scontrol', 'show', 'job', '-o', jid])
            fields = dict(x.split('=', 1) for x in shlex.split(info) if '=' in x)
            if 'direction2' in name.lower() or 'direction2_' in fields.get('Command', '').lower():
                matches.append({'job_id': jid, 'name': name, 'details': info})
        write_json(root/'queue_before_submission.json', dict(utc=utc(), queue=query, matching=matches))
        if matches:
            print('EXISTING_DIRECTION2', matches, flush=True)
            return
        args = ['sbatch', '--parsable', f'--output={root}/job-%j.out', f'--error={root}/job-%j.err',
                str(ROOT / frozen['config']['launcher']), str(root)]
        record = dict(utc=utc(), status='submitting', argv=args)
        write_json(root/'submission.json', record)
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=30)
        record.update(status='submitted' if result.returncode == 0 else 'failed',
                      stdout=result.stdout, stderr=result.stderr, code=result.returncode)
        if result.returncode == 0:
            job_id = result.stdout.strip().split(';')[0]
            if job_id.isdigit():
                record['job_id'] = job_id
            else:
                record['status'] = 'check_accounting'
        write_json(root/'submission.json', record)
        print(json.dumps(record), flush=True)
        result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'submit', 'run', 'holdout'))
    parser.add_argument('--study', required=True, type=Path)
    args = parser.parse_args()
    root = args.study.resolve()
    if args.action == 'freeze':
        root.mkdir(exist_ok=True)
        freeze(root)
    elif args.action == 'submit':
        submit(root)
    elif args.action == 'run':
        return run_study(root)
    else:
        from .paired_quote_holdout import collect
        try:
            collect(root)
        except TimeLimit:
            return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
