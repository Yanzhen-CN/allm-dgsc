"""Launch and audit the registered Direction 3 replication in a pinned source checkout."""
import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


PLAN = Path('configs/dynamic_revision_agent_verify.json')
PLAN_HASH = '55445adc04e0d0302f1015e37591afcdecaa9a85e8a08b9e20c6f01e55c3a8f7'
REFERENCE = Path('results/direction3_context_updates/agent_noise_repair/provenance/session.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs(checkpoint):
    from exp_code.dynamic_revision.known_cases import validate_plan
    from exp_code.dynamic_revision.run import digest_manifest_files

    ref = read(REFERENCE)
    require(sha(PLAN) == PLAN_HASH, 'Registered plan changed')
    sources = {str(p): sha(p) for folder in ('exp_code', 'dg/gemma')
               for p in Path(folder).rglob('*.py')}
    require(sources == ref['source_files_sha256'], 'Model or experiment source differs from reference')
    libraries = {name: version(name) for name in ref['dependencies']}
    require(libraries == ref['dependencies'], f'Dependency versions changed: {libraries}')
    manifest = read(checkpoint / 'verified-manifest.json')
    require(digest_manifest_files(manifest['files']) == manifest['sha256']
            == ref['declared_checkpoint_sha256'], 'Checkpoint manifest identity changed')
    plan = validate_plan(read(PLAN))
    return plan, dict(registered_plan_sha256=PLAN_HASH, source_files=len(sources),
                      checkpoint_manifest_sha256=manifest['sha256'], libraries=libraries,
                      python=sys.version, reference_python=ref['python'])


def allocation(plan):
    fields = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], text=True)
    job = dict(field.split('=', 1) for field in shlex.split(fields) if '=' in field)
    end = datetime.fromisoformat(job['EndTime']).timestamp()
    # RuntimeBudget takes the earlier of this value and the scheduler's actual end.
    plan['runtime_budget']['seconds'] = math.ceil(end - time.time()) + 1
    require(plan['runtime_budget']['seconds'] > plan['runtime_budget']['reserve_seconds'],
            'Allocation has insufficient time to save results')
    return fields.strip()


def gpu():
    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    require(jax.default_backend() == 'gpu' and len(devices) == 1 and jax.devices('cpu'),
            'Expected one default CUDA device and a CPU callback backend')
    device = devices[0]
    require('H100' in device.device_kind, f'Unexpected JAX device {device.device_kind}')
    jnp.ones(1).block_until_ready()

    def query(table, fields):
        output = subprocess.check_output(['nvidia-smi', f'--query-{table}={fields}',
                                          '--format=csv,noheader,nounits'], text=True)
        return [[v.strip() for v in row] for row in csv.reader(output.splitlines())]

    apps = query('compute-apps', 'pid,gpu_uuid')
    own = {uuid for pid, uuid in apps if pid == str(os.getpid())}
    gpus = query('gpu', 'uuid,name,driver_version,memory.total,memory.free')
    assigned = [row for row in gpus if row[0] in own] if own else gpus
    require(len(assigned) == 1, 'Could not identify the allocated physical device')
    uuid, name, driver, total, free = assigned[0]
    require('H100' in name and min(int(total), int(free)) >= 75000,
            f'Insufficient free H100 memory on {uuid}: {free}/{total} MiB')
    require(all(pid == str(os.getpid()) for pid, candidate in apps if candidate == uuid),
            'Another compute process occupies the assigned GPU')
    return dict(gpu=name, uuid=uuid, driver=driver, total_mib=int(total), free_mib=int(free),
                jax_device=str(device), backend=jax.default_backend())


def audit(study, plan):
    from scripts.review_dynamic_revision import review

    root = study / 'run'
    rows, summary = review(root)
    save(study / 'review.json', summary)
    if rows:
        with (study / 'branches.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    expected = {(c['id'], t, a['id']) for c in plan['cases']
                for t in c['update_steps'] for a in c['conditions']}
    measured = {(r['scenario'], r['breakpoint'], r['condition']) for r in rows}
    queue = read(root / 'queue_state.json')
    status = read(root / 'execution_status.json')
    for entry in read(root / 'completed_conditions.json').values():
        record = entry['record']
        folder = root / record['branch']
        require(record['status'] == 'complete' and entry['state_sha256']
                == read(folder / 'validation.json')['state_sha256'], f'Invalid branch {folder}')
    require(status['status'] == 'planned_cases_finished' and not status['pending']
            and not queue['blocked'] and not queue['deferred'] and not any(queue['pending'].values())
            and all(queue['outcomes'].get(c['id']) == 'completed' for c in plan['cases'])
            and len(rows) == len(expected) and measured == expected,
            f'Incomplete registered collection; missing {sorted(expected - measured)}. See review.json')
    print(f'Verified {len(rows)} branch records on {summary["distinct_source_prompts"]} prompts.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'prepare', 'audit'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    plan, identities = inputs(args.checkpoint)
    if args.action == 'audit':
        audit(args.study, plan)
    elif args.action == 'prepare':
        identities['allocation'] = allocation(plan)
        identities['device'] = gpu()
        save(args.study / 'effective-plan.json', plan)
        save(args.study / 'preflight.json', identities)
        print(json.dumps(identities, indent=2))
    else:
        print(json.dumps(identities, indent=2))


if __name__ == '__main__':
    main()
