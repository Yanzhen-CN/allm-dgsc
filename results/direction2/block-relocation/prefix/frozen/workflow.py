"""Submit one paired prefix experiment and verify its raw output."""
import argparse
from datetime import datetime
import fcntl
import getpass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

from alignment import ROOT, STUDY, policy
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from exp_code.positional_intervention.run_batch import environment, scheduler
from scripts.direction2_constructs_retry import check_placement, now, resource_request
from scripts.direction2_constructs_worker import verify_files


CODE = ('protocol.json', 'protocol.sha256', 'alignment.py', 'readout.py', 'historical_reference.py', 'test_alignment.py',
        'workflow.py', 'test_workflow.py', 'run.sbatch')
EVIDENCE = ('cpu-preflight.json', 'historical-reference.json', 'parent-tests.log', 'alignment-tests.log', 'workflow-tests.log')
ENV_FIELDS = ('python', 'executable', 'module_origins', 'dependencies', 'flags')


def check_digest(path, expected):
    require(sha256(path) == expected, 'Digest changed: ' + str(path))


def successful_tests(path):
    text = path.read_text()
    match = re.search(r'^Ran (\d+) tests? in [\d.]+s\s+OK\s*\Z', text, re.M)
    require(match is not None, 'Missing successful unittest result: ' + path.name)
    return int(match[1])


def provenance():
    p = policy()
    parent = ROOT / p['parent']
    for name, digest in p['reference_hashes'].items():
        check_digest(parent / name, digest)
    parent_end = read_json(parent / 'closure.json')
    require(parent_end['scheduler_state'] == 'COMPLETED' and parent_end['replay_exit'] == 0,
            'Historical reference did not close successfully')
    launch = read_json(parent / 'launch_freeze.json')
    collection = read_json(parent / 'collection_freeze.json')
    execution = read_json(parent / 'execution.json')
    previous = ROOT / launch['previous_native_freeze']
    check_digest(previous, launch['previous_native_sha256'])
    native = read_json(previous)['identity']
    runtime = {}
    for hashes in (native['source'], native['files'], launch['sources'], collection['sources']):
        for name, digest in hashes.items():
            require(runtime.setdefault(name, digest) == digest, 'Conflicting historical source: ' + name)
    verify_files(runtime)
    for field in ('reference_tokens', 'reference_loading'):
        digest = execution['reference_sha256' if field == 'reference_tokens' else 'reference_loading_sha256']
        check_digest(ROOT / execution[field], digest)
    return parent, launch, collection, execution, runtime


def check_environment(execution):
    actual = environment()
    ref = read_json(ROOT / execution['reference_loading'])['environment']
    changed = [k for k in ENV_FIELDS if actual[k] != ref[k]]
    require(not changed, 'Native launch environment differs: ' + ', '.join(changed))
    return actual


def freeze():
    digest_file = STUDY / 'freeze.sha256'
    if digest_file.exists():
        verify()
        return
    require(not (STUDY / 'freeze.json').exists(), 'Inspect incomplete freeze')
    _, _, _, execution, runtime = provenance()
    env = check_environment(execution)
    counts = {name: successful_tests(STUDY / name) for name in EVIDENCE if name.endswith('.log')}
    require(min(counts.values()) > 0, 'Empty test suite')
    screen = read_json(STUDY / 'cpu-preflight.json')
    require(screen['status'] == 'passed' and screen['protocol_sha256'] == sha256(STUDY / 'protocol.json') and
            len(screen['screens']) == 2 and all(s['eligibility']['eligible'] for s in screen['screens']),
            'CPU preflight incomplete')
    files = {name: sha256(STUDY / name) for name in CODE + EVIDENCE}
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    write_json(STUDY / 'freeze.json', dict(frozen_at=now(), files=files, git_head=head, historical_sources=runtime,
               environment=env, placement=execution['placement'], tests=counts, protocol_sha256=files['protocol.json']))
    digest_file.write_text(sha256(STUDY / 'freeze.json') + '  freeze.json\n')
    print('Frozen', sum(counts.values()), 'CPU tests and', len(runtime), 'historical identities', flush=True)


def verify():
    check_digest(STUDY / 'freeze.json', (STUDY / 'freeze.sha256').read_text().split()[0])
    frozen = read_json(STUDY / 'freeze.json')
    for name, expected in frozen['files'].items():
        check_digest(STUDY / name, expected)
    _, _, _, _, runtime = provenance()
    require(runtime == frozen['historical_sources'], 'Runtime sources differ from freeze')
    return frozen


def build_registration(run, end_epoch, job, frozen):
    p = policy()
    parent = ROOT / p['parent']
    old = read_json(parent / 'execution.json')
    source = read_json(parent / 'launch_freeze.json')
    collection = read_json(parent / 'collection_freeze.json')
    reg = run / 'registration'
    reg.mkdir()
    shutil.copyfile(parent / 'design.json', reg / 'design.json')
    check_digest(reg / 'design.json', p['reference_hashes']['design.json'])
    selected = {k:old[k] for k in ('native_stack_interval_seconds','reference_tokens','reference_sha256',
                                    'reference_loading','reference_loading_sha256','placement')}
    execution = dict(**selected, job_id=job, gpu_deadline=datetime.fromtimestamp(end_epoch).astimezone().isoformat(),
                     protocol_sha256=frozen['protocol_sha256'], study_freeze_sha256=sha256(STUDY / 'freeze.json'))
    write_json(reg / 'execution.json', execution)
    prefix = STUDY.relative_to(ROOT)
    extra = {str(prefix/name):frozen['files'][name] for name in CODE}
    launch = dict(utc=now(), design_sha256=sha256(reg/'design.json'),
                  execution_sha256=sha256(reg/'execution.json'),
                  previous_native_freeze=source['previous_native_freeze'], previous_native_sha256=source['previous_native_sha256'],
                  git_head=frozen['git_head'], sources={**source['sources'], **extra})
    write_json(reg / 'launch_freeze.json', launch)
    write_json(reg / 'collection_freeze.json', dict(design_sha256=launch['design_sha256'], tests_passed=True,
               tests=frozen['tests'], sources={**collection['sources'],**extra},
               protocol_sha256=frozen['protocol_sha256'], launch_freeze_sha256=sha256(reg/'launch_freeze.json')))
    return reg, execution


def queue():
    return subprocess.check_output(['squeue', '-h', '-u', getpass.getuser(), '-o', '%i|%j|%T'], text=True)


def matching_queue(raw):
    return [r for r in raw.splitlines() if r.split('|')[1].startswith(('direction2','d2-construct'))]


def submit():
    frozen = verify()
    with (ROOT/'outputs/.direction2-constructs-submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = STUDY / 'submission.json'
        if receipt.exists():
            row = read_json(receipt)
            require(row.get('job_id'), 'Inspect pre-existing submission receipt before any further action')
            print(row['job_id'], flush=True)
            return
        raw = queue()
        require(not matching_queue(raw), 'Inspect existing Direction 2 job: ' + raw.strip())
        p = policy()
        allocation = p['allocation']
        minutes = allocation['maximum_minutes']
        placement = frozen['placement']
        require(minutes == 120 and placement['count'] == allocation['count'] == 1 and
                (placement['gres_type'],placement['partition'],placement['qos'],placement['cpus'],placement['memory']) ==
                tuple(allocation[k] for k in ('type','partition','qos','cpus','memory')), 'Different resource plan')
        cmd = ['sbatch', '--parsable', '--time=02:00:00', '--time-min='+str(minutes),
               *resource_request({'placement':placement}, 1),
               '--output='+str(STUDY/'job-%j.out'), '--error='+str(STUDY/'job-%j.err'),
               str(STUDY/'run.sbatch'), str(STUDY)]
        row = dict(time=now(), queue_before=raw.splitlines(), status='submitting', command=cmd,
                   study_freeze_sha256=sha256(STUDY/'freeze.json'))
        write_json(receipt, row)
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        row.update(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode,
                   status='submitted' if result.returncode == 0 else 'rejected')
        if result.returncode == 0:
            row['job_id'] = result.stdout.strip().split(';')[0]
        write_json(receipt, row)
        result.check_returncode()
        require(row['job_id'].isdigit(), 'Unexpected Slurm submission response')
        print(row['job_id'], flush=True)


def decode_passed(mode, code, record):
    known = all(term in record.get('error', '') for term in ('CUDA_ERROR_INVALID_VALUE','memset','jit_unstack'))
    return ((code == 0 and record['status'] == 'passed' and record['verified_batch_members'] == 4) or
            (mode == 'legacy' and code != 0 and record['status'] == 'failed' and known))


def run():
    alloc = scheduler()
    job = alloc['job_id']
    folder = STUDY / ('job-'+job)
    folder.mkdir()
    (folder/'allocation.txt').write_text(alloc['raw']+'\n')
    progress = dict(job=job, status='running', started=now(), stages={})
    def save():
        write_json(folder/'progress.json', progress)
    def stage(name, args, cpu=False):
        remaining = alloc['end_epoch'] - time.time() - 15
        require(remaining > 0, 'Allocation time expired')
        progress['stages'][name] = dict(started=now())
        save()
        print('PREFIX', name, flush=True)
        env = dict(os.environ)
        if cpu:
            env.update(JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        result = subprocess.run([sys.executable, '-B', '-u', *map(str,args)], cwd=ROOT, env=env, timeout=remaining)
        progress['stages'][name].update(returncode=result.returncode, finished=now())
        save()
        return result.returncode
    save()
    try:
        frozen = verify()
        reg, execution = build_registration(folder, alloc['end_epoch'], job, frozen)
        check_environment(execution)
        for mode in ('legacy','host'):
            out = folder/('decode-'+mode)
            rc = stage('decode_'+mode, ['-m','scripts.direction2_constructs_decode','--study',reg,'--out',out,
                                        '--mode',mode,'--platform','gpu','--devices','1'])
            check = read_json(out/'result.json')
            require(decode_passed(mode,rc,check), 'Failed assigned-GPU decode gate: '+mode)
        placement = check_placement(execution['placement'], os.uname().nodename.split('.')[0], check['assigned_gpus'])
        write_json(folder/'placement.json', placement)
        for index in (1,2):
            rc = stage(f'worker_{index}', [STUDY/'workflow.py','worker',folder,index])
            require(rc == 0, f'Worker {index} returned {rc}')
            out = folder/('analysis-worker-1' if index == 1 else 'analysis-final')
            rc = stage(f'replay_{index}', [STUDY/'workflow.py','report',folder,out], cpu=True)
            require(rc == 0, f'CPU verification after worker {index} returned {rc}')
            summary = read_json(out/'summary.json')
            require(summary['completed_layouts'] + summary['skipped_layouts'] == 2*index and
                    all(summary['workers'][str(i)].get('verified') for i in range(1,index+1)),
                    'Missing completed or eligibility-skipped layout')
        progress.update(status='complete', decision=summary['decision'], summary_sha256=sha256(out/'summary.json'))
    except BaseException as error:
        progress.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        progress['ended'] = now()
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('freeze','verify','submit','run'):
        sub.add_parser(name)
    worker_cmd = sub.add_parser('worker')
    worker_cmd.add_argument('folder',type=Path)
    worker_cmd.add_argument('index',type=int,choices=(1,2))
    report_cmd = sub.add_parser('report')
    report_cmd.add_argument('folder',type=Path)
    report_cmd.add_argument('out',type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        from alignment import worker
        verify()
        worker(args.folder/'registration',args.folder,args.index)
    elif args.action == 'report':
        from readout import replay
        verify()
        replay(args.folder,args.out)
    else:
        {'freeze':freeze,'verify':verify,'submit':submit,'run':run}[args.action]()
