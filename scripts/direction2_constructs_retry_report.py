"""Monitor the existing recovery job and publish only checks backed by saved data."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from scripts.direction2_constructs_status import snapshot


TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'PREEMPTED', 'NODE_FAIL', 'TIMEOUT',
            'DEADLINE', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'REVOKED'}


def terminal_workers(workers, state, recovery):
    effective = {index: worker['status'] for index, worker in workers.items()}
    timed_out = state == 'TIMEOUT' or recovery.get('error', '').startswith('TimeoutExpired(')
    for index, status in effective.items():
        stage = recovery.get('stages', {}).get('worker_' + index)
        if status == 'walltime_deferred':
            effective[index] = 'time_limited'
        elif stage and 'finished' not in stage and status not in ('complete', 'failed', 'unstarted'):
            if timed_out:
                effective[index] = 'time_limited'
            elif state in ('PREEMPTED', 'CANCELLED', 'NODE_FAIL', 'OUT_OF_MEMORY', 'REVOKED'):
                effective[index] = state.lower()
    return effective


def monitor(study, job):
    execution = read_json(study / 'execution.json')
    end = datetime.fromisoformat(execution['report_deadline']).timestamp()
    require(read_json(study / 'submission.json')['job_id'] == job, 'Foreign job')
    run = study / ('job-' + job)
    last = None
    while True:
        try:
            record = snapshot(study, job)
        except (OSError, subprocess.SubprocessError) as exc:
            if time.time() >= end:
                raise
            print('Scheduler query:', str(exc), flush=True)
            time.sleep(20)
            continue
        note = {}
        for mode in ('legacy', 'host'):
            path = run / ('decode-' + mode) / 'result.json'
            if path.is_file():
                check = read_json(path)
                note[mode] = {k: check[k] for k in ('status', 'stage', 'error') if k in check}
        record['decode_diagnostics'] = note
        write_json(study / ('status-' + job + '.json'), record)
        key = [record['state'], record['stages'], note, record['queue'][2:3] if record['state'] == 'PENDING' else []]
        if key != last:
            with (study / ('timeline-' + job + '.jsonl')).open('a') as fp:
                fp.write(json.dumps(record) + '\n')
            print(record['time'], key, flush=True)
            last = key
        if record['state'] in TERMINAL or time.time() >= end:
            break
        time.sleep(min(30, max(0, end - time.time())))
    accounting = subprocess.run(['sacct', '-P', '-j', job, '-o',
                                 'JobID,JobName,State,Start,End,Elapsed,ExitCode,NodeList,MaxRSS,AllocTRES'],
                                capture_output=True, text=True, timeout=20, check=True)
    (study / ('accounting-' + job + '.txt')).write_text(accounting.stdout)
    if record['state'] not in TERMINAL:
        write_json(study / ('closure-' + job + '.json'),
                   dict(state=record['state'], analysis='Report deadline reached before terminal accounting'))
        return
    from scripts.direction2_constructs_report import analyze
    from scripts.direction2_constructs_tables import markdown, publish

    out = study / ('analysis-job-' + job)
    workers, units, steps = analyze(study, run, out)
    if units:
        markdown(out)
    validated = {}
    for index in (1, 2):
        worker = run / f'worker_{index}'
        calls = worker / 'decode_transport/calls.json'
        if not calls.exists():
            continue
        rows = read_json(calls)
        complete = [c for c in rows if c['stage'] == 'verified']
        require(all(sha256(calls.parent / c['file']) == c['sha256'] for c in complete),
                'A synchronized host buffer changed')
        smoke = worker / 'loading/native_tokens.npy'
        matches = bool(complete and smoke.is_file() and complete[0]['sha256'] == sha256(smoke))
        if workers[str(index)].get('verified') or workers[str(index)]['status'] == 'complete':
            require(matches and len(complete) == len(rows), 'Output transport did not pass for scientific data')
        validated[str(index)] = dict(calls=len(rows), verified=len(complete), native_smoke_tokens_equal=matches)
    doc = Path(__file__).resolve().parents[1] / execution.get('report_document', 'docs/DIRECTION2_CONSTRUCTS_RECOVERY.md')
    source = run / 'recovery.json'
    states = terminal_workers(workers, record['state'], read_json(source) if source.is_file() else {})
    publish(study, job, out, doc, record['state'], worker_states=states)
    write_json(study / ('closure-' + job + '.json'),
               dict(state=record['state'], workers=states,
                    recorded_worker_states={k: v['status'] for k, v in workers.items()},
                    decode_diagnostics=record['decode_diagnostics'], verified_transfers=validated,
                    validated_units=len(units), observed_branch_steps=len(steps), analysis=str(out)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', required=True, type=Path)
    cli.add_argument('--job', required=True)
    a = cli.parse_args()
    monitor(a.study.resolve(), a.job)
