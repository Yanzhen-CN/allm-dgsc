"""Reconcile the account queue and submit one time-bounded native viability attempt."""

import argparse
from datetime import datetime
import fcntl
import getpass
from pathlib import Path
import subprocess

from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from exp_code.positional_intervention.run_batch import ROOT
from exp_code.positional_intervention.run_paired_quote import utc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    parser.add_argument('--placement',choices=['paired','h100'],required=True)
    parser.add_argument('--attempt',required=True,type=int)
    args=parser.parse_args()
    study=args.study.resolve()
    cfg=read_json(study/'plan.json')['config']
    deadline=datetime.fromisoformat(cfg['gpu_deadline'])
    require((deadline-datetime.now().astimezone()).total_seconds()>65*60,'Insufficient time for another attempt')
    path=study/('submission-attempt-'+str(args.attempt)+'.json')
    with (ROOT/'outputs/.direction2-submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        require(not path.exists(),'Attempt already submitted or recorded')
        queue=subprocess.check_output(['squeue','-h','-u',getpass.getuser(),'-o','%i|%j|%T|%R'],text=True)
        require(not any('direction2' in line.split('|')[1].lower() for line in queue.splitlines()),'Matching native job in queue')
        for old in sorted(study.glob('job-*/status.json')):
            require(read_json(old)['stage']!='complete','The native primary experiment already finished')
        freeze=sha256(study/'source_freeze.json')
        require(freeze==(study/'source_freeze.sha256').read_text().strip() and freeze==read_json(study/'centered_freeze.json')['primary_freeze'],
                'Conflicting source revisions')
        devices=1 if args.placement=='h100' else 2
        resources=['--gres=gpu:h100:1'] if devices==1 else ['--gres=gpu:2','--constraint=l40s|A6000']
        argv=['sbatch','--parsable',*resources,'--cpus-per-task=10','--mem=48G','--time=03:00:00','--time-min=00:45:00','--deadline='+deadline.strftime('%Y-%m-%dT%H:%M:%S'),
              '--output='+str(study/'job-%j.out'),'--error='+str(study/'job-%j.err'),str(ROOT/'scripts/direction2_viability.sbatch'),
              'device',str(study),str(devices)]
        result=subprocess.run(argv,capture_output=True,text=True)
        receipt=dict(utc=utc(),queue=queue,command=argv,rc=result.returncode,stdout=result.stdout,stderr=result.stderr)
        write_json(path,receipt)
        result.check_returncode()
        job=result.stdout.strip().split(';')[0]
        require(job.isdigit(),'Unexpected Slurm receipt')
        write_json(study/('continue-job-'+job+'.json'),dict(job_id=job,source_freeze_sha256=freeze,
                   plan_sha256=sha256(study/'plan.json'),sequential_launcher_sha256=sha256(ROOT/'scripts/direction2_allocation_sequence.py'),
                   centered_freeze_sha256=sha256(study/'centered_freeze.json'),validate_in_first_worker=True,utc=utc()))
        print(job,flush=True)


if __name__=='__main__':
    main()
