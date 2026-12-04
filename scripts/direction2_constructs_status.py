"""Record scheduler and checkpoint transitions for one existing construct job."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

from exp_code.positional_intervention.analyze import read_json,write_json


def snapshot(study, job):
    def query(args):
        r=subprocess.run(args,capture_output=True,text=True,timeout=15)
        return r.returncode,r.stdout.strip(),r.stderr.strip()
    q=query(['squeue','-h','-j',job,'-o','%i|%T|%S|%L|%N|%R'])
    a=query(['sacct','-nPX','-j',job,'-o','JobID,State,Elapsed,Start,End,ExitCode,NodeList'])
    acc=next((l.split('|') for l in a[1].splitlines() if l.startswith(job+'|')),[])
    queue=q[1].splitlines()[0].split('|') if q[1] else []
    state=queue[1] if queue else acc[1].split()[0] if acc else 'UNKNOWN'
    stages={}
    run=study/('job-'+job)
    for worker in (1,2):
        base=run/f'worker_{worker}'
        entry={}
        for filename,field in [('worker.json','status'),('loading/loading.json','stage'),('gsm_gate/checkpoint_gate.json','passed'),
                                ('original_mbpp_gate/gate.json','status'),('custom_gate/gate.json','status')]:
            if (base/filename).exists():
                entry[filename]=read_json(base/filename).get(field)
        stages[str(worker)]=entry
    return dict(time=datetime.now().astimezone().isoformat(),job=job,state=state,queue=queue,accounting=acc,
                errors=[q[2],a[2]],stages=stages)


def watch(study,job):
    deadline=datetime.fromisoformat(read_json(study/'design.json')['report_deadline']).timestamp()
    last=None
    while time.time()<deadline:
        row=snapshot(study,job)
        write_json(study/('status-'+job+'.json'),row)
        key=[row['state'],row['stages'],row['queue'][2] if row['state']=='PENDING' else '']
        if key!=last:
            with (study/('timeline-'+job+'.jsonl')).open('a') as fp:
                fp.write(json.dumps(row)+'\n')
            print(row['time'],row['state'],row['queue'][2:3],row['stages'],flush=True)
            last=key
        if row['state'] in ('COMPLETED','FAILED','CANCELLED','PREEMPTED','NODE_FAIL','TIMEOUT','DEADLINE','OUT_OF_MEMORY','BOOT_FAIL'):
            return
        time.sleep(30 if row['state']=='RUNNING' else 50)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',required=True,type=Path)
    ap.add_argument('--job',required=True)
    args=ap.parse_args()
    watch(args.study,args.job)
