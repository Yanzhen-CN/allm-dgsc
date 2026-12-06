"""Verify compact Direction 2 evidence, or replay it against the original raw checkout."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ARCHIVE = Path(__file__).resolve().parents[1] / 'results/direction2'
STUDIES = {
    'prefix': ('direction2-prefix-alignment-20261205-190350', '14271922', 'workflow.py'),
    'block': ('direction2-block-sc-20261205-194334', '14272003', 'run_sc.py'),
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(label, job):
    folder = ARCHIVE / 'block-relocation' / label
    frozen = folder / 'frozen'
    analysis = folder / 'analysis'
    closure = read_json(folder / 'closure.json')
    require(closure['job'] == job and closure['verified_completion'] is True
            and closure['state'] == 'COMPLETED'
            and closure['summary_sha256'] == digest(analysis / 'summary.json'), f'{job}: invalid closure')
    for worker in closure['workers'].values():
        require(worker['status'] == 'complete' and set(worker['gates'].values()) == {'passed'},
                f'{job}: incomplete native gates')
        require(all(unit['status'] == 'complete' and all(unit['checks'].values())
                    for unit in worker['units'].values()), f'{job}: failed branch checks')
    for name in ('protocol', 'freeze'):
        require(digest(frozen / (name + '.json')) == (frozen / (name + '.sha256')).read_text().split()[0],
                f'{job}: changed {name}')
    for name, expected in read_json(frozen / 'freeze.json')['files'].items():
        require(digest(frozen / name) == expected, f'{job}: changed {name}')
    summary = read_json(analysis / 'summary.json')
    steps, ends = rows(analysis / 'steps.csv'), rows(analysis / 'endpoints.csv')
    require(len(steps) == summary['observed_branch_steps'] and summary['protocol_sha256']
            == digest(frozen / 'protocol.json'), f'{job}: invalid timeline or protocol')
    layout = 'study' if label == 'prefix' else 'layout'
    endpoints = {(r['worker'], r[layout], r['arm']): r for r in ends}
    histories = {}
    for row in steps:
        key = (row['worker'], row[layout], row['arm'])
        histories.setdefault(key, []).append(int(row['step']))
    require(len(endpoints) == len(ends) and histories.keys() == endpoints.keys(),
            f'{job}: missing or duplicate trajectories')
    start = 3 if label == 'prefix' else 4
    for key, sequence in histories.items():
        require(sorted(sequence) == list(range(start, int(endpoints[key]['last_step']) + 1)),
                f'{job}: invalid observation horizon {key}')
    require(set(closure['workers']) == {'1', '2'}, f'{job}: unexpected workers')
    first = [r for r in steps if int(r['step']) == start]
    for worker in closure['workers']:
        if label == 'prefix':
            for name in ('row_zero', 'native_prefix'):
                paired = [r for r in first if (r['worker'], r[layout]) == (worker, name)
                          and r['arm'] in ('scaffold', 'keyword_and_declaration', 'block_and_declaration')]
                counts = {(int(r['destination_correct']), int(r['declaration_correct'])) for r in paired}
                require(len(paired) == 3 and counts == ({(0, 0)} if name == 'row_zero' else {(11, 1)}),
                        f'{job}: prefix counts changed')
                require(endpoints[worker, name, 'block_and_declaration']['final_text_equal'] == 'True',
                        f'{job}: prefix final text changed')
        else:
            for name, expected in [('native_left', (1, 1, 12, 12)), ('reserved_right', (2, 2, 11, 12))]:
                by_arm = {r['arm']: r for r in first if (r['worker'], r[layout]) == (worker, name)}
                arms = ('neither', 'canvas_only', 'sc_only', 'both')
                require(tuple(int(by_arm[a]['conditional']) for a in arms) == expected,
                        f'{job}: factorial cells changed')
                for arm, stop in [('sc_only', '6'), ('both', '5')]:
                    row = endpoints[worker, name, arm]
                    require(row['last_step'] == stop and row['stop'] == 'adaptive' and
                            row['exact_region'] == 'True' and row['final_text_equal'] == 'False'
                            and row['fixture_tests'] == 'passed', f'{job}: endpoint changed {arm}')
    print(f'{job}: {len(endpoints)} complete trajectories and {len(steps)} observed steps')


def index():
    with (ARCHIVE / 'SOURCES.tsv').open(encoding='utf-8', newline='') as stream:
        entries = [row for row in csv.DictReader(stream, delimiter='\t')
                   if row['file'].startswith('block-relocation/')]
    indexed = {row['file'] for row in entries}
    actual = {p.relative_to(ARCHIVE).as_posix() for p in (ARCHIVE / 'block-relocation').rglob('*')
              if p.is_file() and '__pycache__' not in p.parts}
    require(len(entries) == len(indexed) and indexed == actual, 'Incomplete or duplicate evidence index')
    for row in entries:
        require(digest(ARCHIVE / row['file']) == row['sha256'], f'Changed evidence {row["file"]}')
    return entries


def restore_sources(destination):
    repo = ARCHIVE.parents[1]
    frozen = read_json(ARCHIVE / 'block-relocation/prefix/frozen/freeze.json')
    commits = (frozen['git_head'], 'c0acbacebed05d3ba6b088cdf047baa235d6e2bf')
    for name, expected in frozen['historical_sources'].items():
        if name.startswith('outputs/'):
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        current = repo / name
        if current.is_file() and digest(current) == expected:
            shutil.copyfile(current, target)
            continue
        for commit in commits:
            blob = subprocess.run(['git', 'show', f'{commit}:{name}'], capture_output=True, cwd=repo)
            if blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == expected:
                target.write_bytes(blob.stdout)
                break
        else:
            raise ValueError(f'Historical source unavailable: {name}. Fetch the review branch history.')


def replay(raw, entries, scratch):
    # Only data are read from the raw checkout. Code comes from the published files and Git history.
    workspace = scratch / 'source'
    restore_sources(workspace)
    outputs = workspace / 'outputs'
    outputs.mkdir()
    policy = read_json(ARCHIVE / 'block-relocation/prefix/frozen/protocol.json')
    parent = Path(policy['parent'])
    execution = read_json(raw / parent / 'execution.json')
    launch = read_json(raw / parent / 'launch_freeze.json')
    for item in (parent, launch['previous_native_freeze'], execution['reference_loading'], execution['reference_tokens']):
        path = Path(item)
        require(path.parts[0] == 'outputs' and '..' not in path.parts, f'Invalid historical path {item}')
        link = outputs / path.parts[1]
        if not link.is_symlink():
            link.symlink_to((raw / 'outputs' / path.parts[1]).resolve(strict=True), target_is_directory=True)
    for label, (tag, job, _) in STUDIES.items():
        frozen = ARCHIVE / 'block-relocation' / label / 'frozen'
        study = outputs / tag
        shutil.copytree(frozen, study, ignore=shutil.ignore_patterns('__pycache__'))
        job_name = 'job-' + job
        (study / job_name).symlink_to((raw / 'outputs' / tag / job_name).resolve(strict=True), target_is_directory=True)
    for row in entries:
        if '/frozen/' not in row['file']:
            require(digest(raw / row['archive_member']) == row['sha256'],
                    f'Original and archive differ at {row["archive_member"]}')
    env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MPLCONFIGDIR=str(scratch / 'mpl'),
               PYTHONPATH=os.pathsep.join(str(workspace / p) for p in ('.', 'dg', 'tests')))
    for label, (tag, job, entrypoint) in STUDIES.items():
        study = workspace / 'outputs' / tag
        out = scratch / label
        subprocess.run([sys.executable, '-B', str(study / entrypoint), 'report',
                        str(study / f'job-{job}'), str(out)], check=True, env=env, cwd=workspace)
        saved = ARCHIVE / 'block-relocation' / label / 'analysis'
        require({p.name: digest(p) for p in saved.iterdir()} == {p.name: digest(p) for p in out.iterdir()},
                f'{job}: raw replay differs from the published evidence')
        print(f'{job}: all six replayed artifacts match byte for byte')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-checkout', type=Path, help='Also regenerate tables and plots from both raw jobs')
    args = parser.parse_args()
    entries = index()
    for label, (_, job, _) in STUDIES.items():
        verify(label, job)
    print(f'{len(entries)} indexed files match their SHA-256 digests')
    if args.raw_checkout:
        with tempfile.TemporaryDirectory(prefix='direction2-replay-') as tmp:
            replay(args.raw_checkout.resolve(), entries, Path(tmp))


if __name__ == '__main__':
    main()
