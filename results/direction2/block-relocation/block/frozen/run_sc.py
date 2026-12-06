"""Register, submit and verify one two-worker native block-SC experiment."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from block_sc import ROOT,STUDY,protocol
from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from exp_code.positional_intervention.run_batch import scheduler
from scripts.direction2_constructs_retry import check_placement,now,resource_request

p=protocol()
sys.path.append(str(ROOT/p['prefix_study']))
import workflow as prefix

FILES=('protocol.json','protocol.sha256','block_sc.py','collect_sc.py','score_sc.py','preflight.py',
       'test_block_sc.py','test_launch.py','run_sc.py','run.sbatch')


def references():
    for name,digest in p['reference_hashes'].items():
        require(sha256(ROOT/name)==digest,'Changed evidence: '+name)
    frozen=prefix.verify()
    old=ROOT/p['parent']
    return old,frozen


def freeze():
    if (STUDY/'freeze.sha256').exists():
        verify()
        return
    require(not (STUDY/'freeze.json').exists(),'Inspect prior registration')
    old,parent=references()
    evidence=('transport-tests.log','launcher-tests.log','parent-tests.log')
    counts={name:prefix.successful_tests(STUDY/name) for name in evidence}
    screen=read_json(STUDY/'cpu-preflight.json')
    require(screen['status']=='passed' and screen['protocol_sha256']==sha256(STUDY/'protocol.json') and
            len(screen['workers'])==2 and all(w['eligibility']['reserved_right'] for w in screen['workers']),
            'CPU fixture or prerequisites failed')
    env=prefix.check_environment(read_json(old/'execution.json'))
    names=FILES+evidence+('cpu-preflight.json',)
    write_json(STUDY/'freeze.json',dict(time=now(),files={n:sha256(STUDY/n) for n in names},
               tests=counts,environment=env,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               parent_sources=parent['historical_sources'],placement=parent['placement'],plan_sha256=sha256(STUDY/'protocol.json')))
    (STUDY/'freeze.sha256').write_text(sha256(STUDY/'freeze.json')+'  freeze.json\n')
    print('Frozen',sum(counts.values()),'tests and',len(parent['historical_sources']),'historical source identities')


def verify():
    require(sha256(STUDY/'freeze.json')==(STUDY/'freeze.sha256').read_text().split()[0],'Changed freeze')
    f=read_json(STUDY/'freeze.json')
    for n,h in f['files'].items():require(sha256(STUDY/n)==h,'Changed '+n)
    _,parent=references()
    require(f['parent_sources']==parent['historical_sources'],'Historical execution changed')
    return f


def dependency(raw,accounting):
    prior=p['prerequisite_job']
    others=[row for row in prefix.matching_queue(raw) if row.split('|')[:2]!=[prior,'direction2-prefix']]
    require(not others,'Inspect existing related submission: '+str(others))
    rows=[r.split('|') for r in accounting.splitlines() if r.split('|')[0]==prior]
    require(len(rows)==1 and rows[0][1]=='direction2-prefix','Unverified prerequisite')
    state=rows[0][2].split()[0]
    if state=='COMPLETED' and rows[0][3]=='0:0':
        return []
    require(state in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'),'Inspect prerequisite state '+state)
    return ['--dependency=afterok:'+prior,'--kill-on-invalid-dep=yes']


def submit():
    f=verify()
    with (ROOT/'outputs/.direction2-constructs-submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=STUDY/'submission.json'
        if path.exists():
            rec=read_json(path)
            require(rec.get('job_id'),'Inspect the existing submission receipt')
            print(rec['job_id'])
            return
        raw=prefix.queue()
        acct=subprocess.check_output(['sacct','-nXP','-j',p['prerequisite_job'],'-o','JobID,JobName%40,State,ExitCode'],text=True)
        dep=dependency(raw,acct)
        cmd=['sbatch','--parsable','--time=02:00:00','--time-min=120',*dep,
             *resource_request({'placement':f['placement']},1),'--output='+str(STUDY/'job-%j.out'),
             '--error='+str(STUDY/'job-%j.err'),str(STUDY/'run.sbatch'),str(STUDY)]
        rec=dict(time=now(),command=cmd,prior_accounting=acct.strip(),queue_before=raw.splitlines(),
                 freeze_sha256=sha256(STUDY/'freeze.json'),status='submitting')
        write_json(path,rec)
        res=subprocess.run(cmd,capture_output=True,text=True,cwd=ROOT)
        rec.update(status='submitted' if res.returncode==0 else 'rejected',rc=res.returncode,stdout=res.stdout,stderr=res.stderr)
        if res.returncode==0:rec['job_id']=res.stdout.strip().split(';')[0]
        write_json(path,rec)
        res.check_returncode()
        require(rec['job_id'].isdigit(),'Unexpected Slurm receipt')
        print(rec['job_id'])


def registration(run,end,f):
    parent=ROOT/p['parent']; reg=run/'registration'
    reg.mkdir()
    shutil.copyfile(parent/'design.json',reg/'design.json')
    source=read_json(parent/'launch_freeze.json')
    existing=read_json(parent/'execution.json')
    extra={str((STUDY/n).relative_to(ROOT)):f['files'][n] for n in FILES}
    execution={k:existing[k] for k in ('reference_tokens','reference_sha256','reference_loading','reference_loading_sha256',
                                        'native_stack_interval_seconds','placement')}
    execution.update(gpu_deadline=datetime.fromtimestamp(end).astimezone().isoformat(),study_freeze_sha256=sha256(STUDY/'freeze.json'))
    write_json(reg/'execution.json',execution)
    launch=dict(design_sha256=sha256(reg/'design.json'),execution_sha256=sha256(reg/'execution.json'),git_head=f['git_head'],
                sources={**source['sources'],**extra},previous_native_freeze=source['previous_native_freeze'],
                previous_native_sha256=source['previous_native_sha256'])
    write_json(reg/'launch_freeze.json',launch)
    write_json(reg/'collection_freeze.json',dict(design_sha256=launch['design_sha256'],launch_freeze_sha256=sha256(reg/'launch_freeze.json'),
               protocol_sha256=f['plan_sha256'],tests_passed=True,tests=f['tests'],
               sources={**read_json(parent/'collection_freeze.json')['sources'],**extra}))
    return reg,execution


def run():
    alloc=scheduler();folder=STUDY/('job-'+alloc['job_id'])
    folder.mkdir()
    (folder/'allocation.txt').write_text(alloc['raw']+'\n')
    progress=dict(job=alloc['job_id'],status='running',started=now(),stages={})
    def save():write_json(folder/'progress.json',progress)
    def stage(name,args,cpu=False):
        remain=alloc['end_epoch']-time.time()-20
        require(remain>0,'No time left in allocation')
        progress['stages'][name]=dict(start=now());save()
        print('BLOCK_SC',name,flush=True)
        env=dict(os.environ)
        if cpu:env.update(JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        rc=subprocess.run([sys.executable,'-B','-u',*map(str,args)],cwd=ROOT,env=env,timeout=remain).returncode
        progress['stages'][name].update(end=now(),returncode=rc);save()
        return rc
    save()
    try:
        reg,execution=registration(folder,alloc['end_epoch'],verify())
        prefix.check_environment(execution)
        for mode in ('legacy','host'):
            dst=folder/('decode-'+mode)
            rc=stage('decode_'+mode,['-m','scripts.direction2_constructs_decode','--study',reg,'--out',dst,
                                     '--mode',mode,'--platform','gpu','--devices','1'])
            dec=read_json(dst/'result.json')
            require(prefix.decode_passed(mode,rc,dec),'Failed decode on '+mode)
        placement=check_placement(execution['placement'],os.uname().nodename.split('.')[0],dec['assigned_gpus'])
        write_json(folder/'placement.json',placement)
        for index in (1,2):
            require(stage(f'worker_{index}',[STUDY/'run_sc.py','worker',folder,index])==0,'Native worker failed')
            out=folder/('analysis-final' if index==2 else 'analysis-worker-1')
            require(stage(f'cpu_replay_{index}',[STUDY/'run_sc.py','report',folder,out],True)==0,'Raw replay failed')
            record=read_json(out/'summary.json')
            require(record['completed']+len(record['skips'])==2*index and
                    all(record['workers'][str(i)].get('verified') for i in range(1,index+1)),'Incomplete denominator or gates')
        progress.update(status='complete',decision=record['by_layout'],summary_sha256=sha256(out/'summary.json'))
    except BaseException as exc:
        progress.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        progress['ended']=now();save()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='action',required=True)
    for name in ('freeze','verify','submit','run','status','watch'):cmd.add_parser(name)
    for name in ('worker','report'):
        q=cmd.add_parser(name);q.add_argument('folder',type=Path)
        if name=='worker':q.add_argument('index',type=int,choices=(1,2))
        else:q.add_argument('out',type=Path)
    args=cli.parse_args()
    if args.action=='worker':
        verify()
        from collect_sc import worker
        worker(args.folder/'registration',args.folder,args.index)
    elif args.action=='report':
        verify()
        from score_sc import replay
        replay(args.folder,args.out)
    elif args.action in ('status','watch'):
        import json,status
        status.STUDY=STUDY
        if args.action=='status':print(json.dumps(status.snapshot(),indent=2))
        else:status.watch()
    else:
        {'freeze':freeze,'verify':verify,'submit':submit,'run':run}[args.action]()
