"""Recover the frozen pilot with verified old evidence and sequential processes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .analyze import read_json, write_json, sha256
from .run_batch import (ROOT, completed_valid, probe_request, source_files,
                        environment, validate_design, scheduler)

LIFECYCLE_CHANGES = {
    'exp_code/positional_intervention/run_batch.py',
    'exp_code/positional_intervention/batch_gates.py',
    'exp_code/positional_intervention/resident_position.py',
}


def compatible_bases(previous, current):
    for key in previous:
        if key not in ('source_files', 'source_sha256') and previous[key] != current[key]:
            raise ValueError('Incompatible prior experiment identity: '+key)
    changed = {p for p,h in previous['source_files'].items() if current['source_files'].get(p) != h}
    if changed-LIFECYCLE_CHANGES:
        raise ValueError('Scientific source changed: '+repr(sorted(changed-LIFECYCLE_CHANGES)))
    return sorted(changed)


def verify_prior(prior, current_base):
    manifest = read_json(prior/'manifest.json')
    changed = compatible_bases(manifest['base_identity'], current_base)
    result = {}
    for name, record in manifest['items'].items():
        if record['status'] == 'complete':
            if not completed_valid(prior, record, manifest['collection_identity_sha256'],
                                   probe_request(manifest['base_identity']['design'], record['design'])):
                raise ValueError('Prior completion failed artifact validation: '+name)
            result[name] = dict(status='complete', reused=True, source=str(prior),
                probe_path=record['probe_path'], identity_sha256=record['identity_sha256'])
        elif record['status'] == 'skipped':
            eligibility = read_json(prior/record['output_path']/'eligibility.json')
            if eligibility != record['eligibility'] or eligibility['eligible'] or not eligibility['reasons']:
                raise ValueError('Invalid saved eligibility skip: '+name)
            if name != 't4_quote_half' or any(p >= .01 for p in eligibility['anchor_probabilities']):
                raise ValueError('Unexpected prior skip')
            result[name] = dict(status='skipped', reused=True, source=str(prior),
                eligibility=eligibility, output_path=record['output_path'])
        else:
            result[name] = dict(status='pending', previous_status=record['status'])
    return manifest, result, changed


def prepare_recovery(prior, config_path):
    """Verify old evidence and unchanged settings without initializing a GPU."""
    design = read_json(config_path)
    config = read_json(ROOT/design['run_config'])
    validate_design(design, config)
    old = read_json(prior/'manifest.json')
    env = environment()
    base = dict(old['base_identity'], source_files=source_files(), design=design, run_config=config,
        design_file_sha256=sha256(config_path), run_config_file_sha256=sha256(ROOT/design['run_config']),
        python=env['python'], executable=env['executable'], dependencies=env['dependencies'],
        flags=env['flags'], module_origins=env['module_origins'])
    old, items, changed = verify_prior(prior, base)
    return old, items, changed, design, config, base


def verify_execution_identity(previous, current, migration=None):
    for key in ('checkpoint', 'effective_jax_config'):
        if current[key] != previous[key]:
            raise ValueError('Changed scientific identity: '+key)
    expected_gpu = previous['gpu'] if migration is None else migration['validated_gpu']
    if current['gpu'] != expected_gpu:
        raise ValueError('GPU identity differs from the validated execution hardware')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/direction2_pilot.json')
    parser.add_argument('--hardware-policy', type=Path)
    parser.add_argument('--loading-validation', type=Path)
    parser.add_argument('--quote-memory-policy', choices=('observe', 'cleanup'), default='observe')
    args = parser.parse_args(argv)
    if bool(args.hardware_policy) != bool(args.loading_validation):
        parser.error('--hardware-policy and --loading-validation must be supplied together')
    prior, output = args.prior.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Import no JAX backend in this supervisor: only its one child owns the GPU.
    old, items, changed, design, config, base = prepare_recovery(prior, args.config)
    old_identity = read_json(prior/old['attempts'][-1]['path']/'identity.json')
    migration = None
    if args.hardware_policy:
        from .hardware_recovery import validate_plan, validate_loading, verify_assigned_gpu
        policy = read_json(args.hardware_policy)
        validate_plan(policy, old, items, base['source_files'])
        migration = validate_loading(policy, old, old_identity, base,
                                     args.loading_validation, os.environ.get('SLURM_JOB_ID'),
                                     prior.parent/'loading'/'loading_validation.json')
        verify_assigned_gpu(migration)
        write_json(output/'hardware_migration.json', migration)
    summary = dict(status='running', created_utc=datetime.now(timezone.utc).isoformat(),
        prior=str(prior), items=items, processes=[], reviewed_lifecycle_source_changes=changed,
        reuse_policy='Prior sessions retain their own source/hardware identities and baselines; hashes and all gates revalidated. Only lifecycle changes allowed.',
        process_policy='Sequential fresh model process per configuration; no GPU snapshots loaded from disk.')
    if migration:
        summary['hardware_migration'] = migration
        summary['reuse_policy'] = policy['hardware_policy']
    write_json(output/'frozen_design.json', design)
    def save(): write_json(output/'recovery_manifest.json', summary)
    save()
    def run(item, policy, label):
        if scheduler()['remaining_seconds'] < 1800+120:
            summary['status']='walltime_deferred'; save(); return False
        folder = output/label
        command = [sys.executable, '-u', '-m', 'exp_code.positional_intervention.run_batch',
            '--config', str(args.config.resolve()), '--output', str(folder),
            '--items', item, '--memory-policy', policy]
        process = dict(item=item, policy=policy, output=str(folder), command=command,
            stdout=str(output/(label+'.out')), stderr=str(output/(label+'.err')), status='running')
        summary['status']='running'
        summary['processes'].append(process); save()
        print('RECOVERY_PROCESS_START', json.dumps(process), flush=True)
        with Path(process['stdout']).open('x') as stdout, Path(process['stderr']).open('x') as stderr:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
            process['pid']=child.pid; save()
            previous_handler=signal.getsignal(signal.SIGTERM)
            def terminate(signum, frame): child.terminate()
            signal.signal(signal.SIGTERM, terminate)
            try: code=child.wait()
            finally: signal.signal(signal.SIGTERM, previous_handler)
        process.update(exit_code=code, status='passed' if code==0 else 'failed')
        if not (folder/'manifest.json').exists():
            save(); raise RuntimeError('Child did not produce a manifest')
        manifest=read_json(folder/'manifest.json')
        compatible_bases(old['base_identity'], manifest['base_identity'])
        attempt=manifest['attempts'][-1]
        if 'identity_sha256' in attempt:
            identity=read_json(folder/attempt['path']/'identity.json')
            verify_execution_identity(old_identity, identity, migration)
        record=manifest['items'][item]
        if code==0 and record['status']=='complete' and completed_valid(folder,record,record['identity_sha256'],probe_request(design,record['design'])):
            items[item]=dict(status='complete', reused=False, source=str(folder),
                probe_path=record['probe_path'], identity_sha256=record['identity_sha256'])
        elif code==0 and record['status']=='skipped':
            items[item]=dict(status='skipped', reused=False, source=str(folder), eligibility=record['eligibility'])
        else:
            items[item]=dict(status='failed', source=str(folder), error=attempt.get('error') or 'Artifact validation failed')
            summary['status']='failed'
        save()
        print('RECOVERY_PROCESS_END', item, code, flush=True)
        return code==0 and items[item]['status'] in ('complete','skipped')
    try:
        # The original R6000 entrypoint retains its observe-first diagnostic.
        # Explicit hardware recovery uses cleanup in each fresh process.
        if items['t2_quote_full']['status']=='pending':
            if not run('t2_quote_full',args.quote_memory_policy,'quote_full_fresh'):
                if summary['status']=='walltime_deferred': return 3
                error=items['t2_quote_full'].get('error') or ''
                if args.quote_memory_policy=='cleanup': return 1
                if 'RESOURCE_EXHAUSTED' not in error:
                    raise RuntimeError('Fresh diagnostic failed a non-memory gate; collection stopped')
                if not run('t2_quote_full','cleanup','quote_full_released'): return 1
        if items['t2_return_full']['status']=='pending':
            if not run('t2_return_full','cleanup','return_full_released'): return 1
        summary['status']='complete' if all(r['status'] in ('complete','skipped') for r in items.values()) else 'incomplete'
        save()
        # CPU-only analysis runs after the model child exits. Session baselines
        # remain separate, including the reused original probes.
        for item,record in items.items():
            if record['status']!='complete': continue
            destination=output/'analysis'/item
            analysis_command=[sys.executable,'-m','exp_code.positional_intervention.analyze',
                '--probe',str(Path(record['source'])/record['probe_path']),
                '--output',str(destination), '--tokenizer',str(Path(config['checkpoint'])/'tokenizer.model')]
            with (output/(item+'_analysis.log')).open('x') as log:
                subprocess.run(analysis_command,cwd=ROOT,env=dict(os.environ,JAX_PLATFORMS='cpu'),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            record['analysis']=str(destination);save()
        return 0 if summary['status']=='complete' else 1
    except BaseException as error:
        summary.update(status='failed', error=repr(error)); raise
    finally:
        save()


if __name__ == '__main__':
    raise SystemExit(main())
