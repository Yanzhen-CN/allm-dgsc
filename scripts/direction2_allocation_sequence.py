"""Close the frozen primary study before admitting its independently registered confirmation."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from exp_code.positional_intervention.run_batch import ROOT
from exp_code.positional_intervention.run_paired_quote import utc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--devices',type=int,required=True)
    args=parser.parse_args()
    study=args.study.resolve()
    job=os.environ['SLURM_JOB_ID']
    run=study/('job-'+job)
    cmd=[sys.executable,'-u','-m']
    common=['--study',str(study),'--devices',str(args.devices)]
    sequence=dict(started=utc(),primary='running',centered='conditional')
    write_json(run/'sequence.json',sequence)
    primary=subprocess.run(cmd+['exp_code.positional_intervention.run_viability','--action','science',*common],cwd=ROOT)
    sequence.update(primary_exit=primary.returncode,primary_ended=utc(),primary='complete' if primary.returncode==0 else 'incomplete')
    if primary.returncode:
        sequence.update(centered='not_started_primary_incomplete')
        write_json(run/'sequence.json',sequence)
        return primary.returncode
    require(read_json(run/'status.json')['stage']=='complete','Unfinished primary study')
    bound=read_json(study/('continue-job-'+job+'.json'))
    require(sha256(study/'centered_freeze.json')==bound['centered_freeze_sha256'],'Changed independent confirmation freeze')
    freeze=read_json(study/'centered_freeze.json')
    require(all(sha256(ROOT/k)==v for k,v in freeze['source'].items()),'Changed confirmation source')
    sequence.update(centered='starting')
    write_json(run/'sequence.json',sequence)
    result=subprocess.run(cmd+['scripts.direction2_centered_trial',*common],cwd=ROOT)
    final=run/'centered_confirmation/manifest.json'
    sequence.update(centered=read_json(final)['status'] if final.exists() else 'failed',centered_exit=result.returncode,ended=utc())
    write_json(run/'sequence.json',sequence)
    return result.returncode


if __name__=='__main__':
    sys.exit(main())
