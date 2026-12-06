"""Submit or execute one bounded retry of the frozen construct panel."""
import argparse
from datetime import datetime
import fcntl
import getpass
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from exp_code.positional_intervention.run_batch import ROOT, scheduler


def now():
    return datetime.now().astimezone().isoformat()


def registration(study):
    launch = read_json(study / 'launch_freeze.json')
    execution = read_json(study / 'execution.json')
    require(sha256(study / 'execution.json') == launch['execution_sha256'], 'Execution identity mismatch')
    require(all(sha256(ROOT / name) == digest for name, digest in launch['sources'].items()),
            'Recovery source differs from registration')
    require(all(sha256(study / name) == digest for name, digest in execution['study_inputs'].items()),
            'Frozen study inputs differ')
    require(sha256(study / 'launch_freeze.json') == read_json(study / 'collection_freeze.json')['launch_freeze_sha256'],
            'Foreign collection registration')
    require(execution['maximum_submissions'] == 1 and 0 < execution['allocation_seconds'] <= 9000,
            'Unbounded recovery request')
    return execution


def resource_request(execution, devices):
    placement = execution.get('placement')
    if placement is None:
        return ['--gres=gpu:h100:1'] if devices == 1 else ['--gres=gpu:2', '--constraint=A6000|l40s']
    require(devices == placement['count'], 'Device count differs from the registered placement')
    args = ['--nodelist=' + placement['node']] if placement.get('node') else []
    args += [f"--gres=gpu:{placement['gres_type']}:{devices}",
             '--partition=' + placement['partition'], '--qos=' + placement['qos']]
    if 'cpus' in placement:
        args += [f"--cpus-per-task={placement['cpus']}", '--mem=' + placement['memory']]
    return args


def check_placement(placement, node, gpus):
    require(not placement.get('node') or node == placement['node'], 'Assigned node differs from registration')
    require(len(gpus) == placement['count'] == len({g['uuid'] for g in gpus}) and
            all(g['name'] == placement['model'] for g in gpus), 'Assigned GPUs differ from registration')
    if 'minimum_total_mib' in placement:
        require(all(int(g['memory.total']) >= placement['minimum_total_mib'] for g in gpus),
                'Insufficient physical GPU memory for the registered placement')
    drivers = {g['driver_version'] for g in gpus}
    require(len(drivers) == 1 and all(drivers), 'Cannot identify the driver on the assigned GPUs')
    return dict(node=node, gpus=gpus, recorded_reference_driver=placement['reference_driver'],
                driver_matches_reference=drivers == {placement['reference_driver']})


def verify_predecessor(accounting, job, expected_state):
    rows = [line.strip().split('|') for line in accounting.splitlines()]
    matches = [row for row in rows if len(row) == 7 and row[0] == job]
    require(len(matches) == 1 and expected_state in ('FAILED', 'DEADLINE')
            and matches[0][1] == expected_state, 'Predecessor accounting differs from registration')
    if expected_state == 'DEADLINE':
        _, _, _, start, elapsed, nodes, resources = matches[0]
        require(start in ('None', 'Unknown') and elapsed == '0' and nodes == 'None assigned' and not resources,
                'Deadline predecessor has evidence of execution')


def submit(study, devices):
    execution = registration(study)
    remaining = datetime.fromisoformat(execution['gpu_deadline']).timestamp() - time.time()
    minimum = execution.get('minimum_allocation_minutes', 55)
    require(0 < minimum * 60 <= min(remaining, execution['allocation_seconds']),
            'Recovery window cannot fit the registered minimum runtime')
    with (ROOT / 'outputs/.direction2-constructs-submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = study / 'submission.json'
        require(not receipt.exists(), 'This recovery already has a submission record')
        queued = subprocess.check_output(['squeue', '-h', '-u', getpass.getuser(), '-o', '%i|%j|%T'], text=True)
        require(not any(row.split('|')[1].startswith(('direction2', 'd2-construct')) for row in queued.splitlines()),
                'Existing Direction 2 job; inspect the current queue')
        parent = str(execution.get('prior_job_id') or execution['prior_failed_job'])
        account = subprocess.check_output(['sacct', '-nXP', '-j', parent, '-o',
                                           'JobID,State,ExitCode,Start,ElapsedRaw,NodeList,AllocTRES'], text=True)
        verify_predecessor(account, parent, execution.get('prior_job_state', 'FAILED'))
        resource = resource_request(execution, devices)
        hours, rest = divmod(execution['allocation_seconds'], 3600)
        minutes, seconds = divmod(rest, 60)
        deadline = datetime.fromisoformat(execution['gpu_deadline']).strftime('%Y-%m-%dT%H:%M:%S')
        cmd = ['sbatch', '--parsable', f'--time={hours:02d}:{minutes:02d}:{seconds:02d}',
               f'--time-min={minimum}', '--deadline=' + deadline,
               *resource, '--output=' + str(study / 'job-%j.out'), '--error=' + str(study / 'job-%j.err'),
               str(ROOT / 'scripts/direction2_constructs_retry.sbatch'), str(study), str(devices)]
        row = dict(time=now(), queue_before=queued.splitlines(), parent_accounting=account.strip(),
                   command=cmd, status='submitting', execution_sha256=sha256(study / 'execution.json'))
        write_json(receipt, row)
        result = subprocess.run(cmd, capture_output=True, text=True)
        row.update(status='submitted' if result.returncode == 0 else 'rejected', rc=result.returncode,
                   stdout=result.stdout, stderr=result.stderr)
        if result.returncode == 0:
            row['job_id'] = result.stdout.strip().split(';')[0]
        write_json(receipt, row)
        result.check_returncode()
        print(row['job_id'], flush=True)


def run(study, devices):
    execution = registration(study)
    alloc = scheduler()
    job = os.environ['SLURM_JOB_ID']
    folder = study / ('job-' + job)
    folder.mkdir()
    (folder / 'allocation.txt').write_text(alloc['raw'] + '\n')
    end = min(alloc['end_epoch'], datetime.fromisoformat(execution['gpu_deadline']).timestamp(),
              time.time() + execution['allocation_seconds'])
    progress = dict(job=job, started=now(), stages={}, status='running')

    def run_stage(name, module, args):
        remaining = end - time.time() - 15
        require(remaining > 0, 'GPU time expired')
        progress['stages'][name] = {'started': now()}
        write_json(folder / 'recovery.json', progress)
        print('RECOVERY', name, flush=True)
        result = subprocess.run([sys.executable, '-u', '-m', module, *map(str, args)], timeout=remaining)
        progress['stages'][name].update(returncode=result.returncode, finished=now())
        write_json(folder / 'recovery.json', progress)
        return result.returncode

    try:
        for mode in ('legacy', 'host'):
            dest = folder / ('decode-' + mode)
            code = run_stage('decode_' + mode, 'scripts.direction2_constructs_decode',
                             ['--study', study, '--out', dest, '--platform', 'gpu', '--devices', devices, '--mode', mode])
            check = read_json(dest / 'result.json')
            known_error = all(s in check.get('error', '') for s in ('CUDA_ERROR_INVALID_VALUE', 'memset', 'jit_unstack'))
            require((code == 0 and check['status'] == 'passed' and check['verified_batch_members'] == 4)
                    or (mode == 'legacy' and code != 0 and check['status'] == 'failed' and known_error),
                    'Decode gate failed: ' + mode)
        if 'placement' in execution:
            placement = check_placement(execution['placement'], os.uname().nodename.split('.')[0], check['assigned_gpus'])
            write_json(folder / 'placement.json', placement)
        for index in (1, 2):
            code = run_stage(f'worker_{index}', 'scripts.direction2_constructs_worker',
                             ['--study', study, '--run', folder, '--worker', index, '--devices', devices])
            require(code == 0, f'Worker {index} exited with code {code}')
            worker = folder / f'worker_{index}'
            calls = read_json(worker / 'decode_transport/calls.json')
            require(calls and all(c['stage'] == 'verified' and sha256(worker / 'decode_transport' / c['file']) == c['sha256']
                                  for c in calls), 'Unverified native output transport')
            require(calls[0]['sha256'] == sha256(worker / 'loading/native_tokens.npy'),
                    'Recovered host buffer differs from the saved native generation')
        progress['status'] = 'complete'
    except BaseException as exc:
        progress.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        progress['ended'] = now()
        write_json(folder / 'recovery.json', progress)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['submit', 'run'])
    cli.add_argument('--study', required=True, type=Path)
    cli.add_argument('--devices', required=True, type=int, choices=(1, 2))
    a = cli.parse_args()
    (submit if a.action == 'submit' else run)(a.study.resolve(), a.devices)
