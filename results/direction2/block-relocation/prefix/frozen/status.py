"""Read-only Slurm status with an optional background watcher for this one submission."""
from datetime import datetime
import fcntl
import getpass
import subprocess
import sys
import time

from alignment import STUDY
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json

TERMINAL = {'BOOT_FAIL','CANCELLED','COMPLETED','DEADLINE','FAILED','NODE_FAIL','OUT_OF_MEMORY',
            'PREEMPTED','REVOKED','SPECIAL_EXIT','TIMEOUT'}


def query(*args):
    return subprocess.check_output(args, text=True, timeout=20).strip()


def snapshot():
    job = read_json(STUDY/'submission.json')['job_id']
    require(job.isdigit(), 'Invalid job ID')
    accounting = query('sacct','-nXP','-j',job,'-o','JobID,State,ExitCode,Start,End,Elapsed,NodeList')
    records = [r.split('|') for r in accounting.splitlines() if r.split('|')[0] == job]
    require(len(records)<=1, 'Ambiguous scheduler accounting')
    account_state = records[0][1].split()[0] if records else 'UNKNOWN'
    queued = ''
    if account_state not in TERMINAL:
        active = query('squeue','-h','-u',getpass.getuser(),'-o','%i|%T|%M|%S|%R')
        queued = next((line for line in active.splitlines() if line.split('|')[0] == job),'')
    state = queued.split('|')[1] if queued else account_state
    run = STUDY/('job-'+job)
    progress = read_json(run/'progress.json') if (run/'progress.json').exists() else {}
    row = dict(job=job,time=datetime.now().astimezone().isoformat(),state=state,queue=queued,accounting=accounting,
               workflow=progress.get('status','unstarted'),workers={})
    for i in (1,2):
        path = run/f'worker_{i}/worker.json'
        if path.exists():
            w = read_json(path)
            row['workers'][str(i)] = dict(status=w['status'],gates=w['gates'],units=w['units'])
    if state in TERMINAL:
        summary = run/'analysis-final/summary.json'
        intact = (progress.get('status')=='complete' and summary.exists() and sha256(summary)==progress.get('summary_sha256'))
        row['verified_completion'] = bool(state=='COMPLETED' and records and records[0][2]=='0:0' and intact)
        if intact:
            row.update(decision=progress['decision'],summary=str(summary),summary_sha256=sha256(summary))
    return row


def watch():
    with (STUDY/'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                if (STUDY/'closure.json').exists():
                    return
                row = snapshot()
                print(row['time'],row['job'],row['state'],row['workflow'],flush=True)
                write_json(STUDY/'scheduler-status.json',row)
                if row['state'] in TERMINAL and row['accounting']:
                    (STUDY/'terminal-accounting.txt').write_text(row['accounting']+'\n')
                    write_json(STUDY/'closure.json',row)
                    return
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print('Status lookup:',repr(error),flush=True)
            time.sleep(180)


if __name__ == '__main__':
    import json
    if sys.argv[1:] == ['watch']:
        watch()
    elif not sys.argv[1:]:
        print(json.dumps(snapshot(), indent=2))
    else:
        raise SystemExit('Use status.py [watch]')
