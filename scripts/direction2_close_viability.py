"""Summarize terminal Slurm attempts, validated outcomes and censored units."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess

from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from scripts.direction2_viability_report import build


def close(study,job,output=None):
    cfg=read_json(study/'plan.json')['config']
    terminal={'COMPLETED','FAILED','CANCELLED','TIMEOUT','PREEMPTED','DEADLINE','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL'}
    jobs={}
    for f in [*study.glob('submission-device*.json'),*study.glob('submission-attempt*.json')]:
        submission=read_json(f)
        j=submission.get('job_id') or submission['stdout'].strip().split(';')[0]
        require(j.isdigit(),'Invalid GPU submission receipt')
        raw=subprocess.check_output(['sacct','-nP','-j',j,'-o','JobID,State,Elapsed,Start,End,ExitCode,NodeList,AllocTRES,MaxRSS'],text=True)
        lines=[l.split('|') for l in raw.splitlines() if l.startswith(j+'|')]
        require(len(lines)==1 and lines[0][1].split()[0] in terminal,'Attempt is still pending, running, or missing from accounting')
        jobs[j]=dict(state=lines[0][1],elapsed=lines[0][2],start=lines[0][3],end=lines[0][4],
                     exit_code=lines[0][5],node=lines[0][6],resources=lines[0][7],receipt=f.name)
        saved = study/('accounting-'+j+'.txt')
        if not saved.exists():
            saved.write_text(raw)
        elif saved.read_text() != raw:
            observation = study/('accounting-'+j+'-at-close-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.txt')
            with observation.open('x') as stream:
                stream.write(raw)
            jobs[j]['accounting_at_close'] = observation.name
    require(job in jobs,'No receipt for final job')
    run=study/('job-'+job)
    output=output if output is not None else study/('analysis-final-'+job)
    info=build(study,output)
    primary={}
    results=info['jobs'].get(run.name,{})
    for name in ('primary_1','primary_2'):
        w=results.get('workers',{}).get(name,{})
        unit=w.get('cases',{}).get(cfg['primary_case'],{})
        entries={}
        for arm in cfg['arms']:
            r=unit.get('arms',{}).get(arm,{})
            entries[arm]=dict(status=r.get('status','not_collected'),reason=r.get('reason'),coherent=r.get('coherent'),
                              native_focus_stop=unit.get('native_focus_stop'))
        load_path=run/name/'loading/loading.json'
        load=read_json(load_path) if load_path.exists() else {}
        gsm_path=run/name/'native_gate/checkpoint_gate.json'
        gsm=read_json(gsm_path) if gsm_path.exists() else {}
        mbpp=w.get('gates',{}).get(cfg['primary_case']) or {}
        primary[name]=dict(status=w.get('status','not_collected'),arms=entries,error=w.get('error') or load.get('error'),
            weight_loads=load.get('load_attempts',0),loading_status=load.get('status','not_collected'),loading_stage=load.get('stage'),
            original_native_generation=load.get('status')=='passed',gsm_gate=gsm.get('passed'),mbpp_gate=mbpp.get('status'),
            mbpp_checks=mbpp.get('checks'),gpus=load.get('gpus'))
    confirmation=results.get('centered_confirmation',{})
    conditional=results.get('conditional') or {'status':'not_reached'}
    if conditional['status']=='conditional' and results.get('advance') is None:
        conditional={'status':'not_reached','reason':'The technical replication stage did not reach its decision.'}
    summary=dict(created=datetime.now().astimezone().isoformat(),job=job,attempts=jobs,primary=primary,conditional=conditional,
                 centered_confirmation=confirmation.get('status','not_collected'),
                 centered_reason=confirmation.get('reason') or confirmation.get('error'),centered_sham=confirmation.get('sham'),
                 native_pairs=info['validated_native_pairs'],native_directions=info['native_directions'],
                 report_source_sha256=sha256(Path(__file__).with_name('direction2_viability_report.py')))
    write_json(output/'collection_status.json',summary)
    lines=['# Native collection status','',f"Final accounting was read at {summary['created']}.",'',
           '| GPU job | State | Node | Elapsed | Exit |','| --- | --- | --- | --- | --- |']
    lines.extend(f"| {j} | {r['state']} | {r['node']} | {r['elapsed']} | {r['exit_code']} |" for j,r in jobs.items())
    lines+=['','| Process | Weight loads attempted | Original native generation | GSM parity | MBPP parity |',
            '| --- | ---: | --- | --- | --- |']
    for name,w in primary.items():
        generation='passed' if w['original_native_generation'] else 'unverified'
        gsm='passed' if w['gsm_gate'] is True else 'failed' if w['gsm_gate'] is False else 'unverified'
        lines.append(f"| {name} | {w['weight_loads']} | {generation} | {gsm} | {w['mbpp_gate'] or 'unverified'} |")
    lines+=['','| MBPP277 process | Arm | Status | Reason or directional result |','| --- | --- | --- | --- |']
    for name,w in primary.items():
        for arm,r in w['arms'].items():
            detail=r['reason'] or ('Both pooled directions and at least two tokens passed' if r['coherent'] is True
                                  else 'The directional criterion failed' if r['coherent'] is False else '')
            lines.append(f"| {name} | {arm} | {r['status']} | {detail} |")
    lines+=['',f"Conditional prompt stage was **{conditional['status']}**. The independent centered confirmation was **{summary['centered_confirmation']}**.",
            '',f"Fully validated new two-direction dose pairs across these attempts totaled **{summary['native_pairs']}**."]
    if confirmation.get('sham'):
        h=confirmation['sham']
        lines+=['',f"The repeated physical sham agreed in full state and events. Its largest step-3 unedited probability difference was "
                f"{h['max_step3_unedited_delta']:.8g}. Its baseline and sham endpoints were {h['stops']['baseline']} and {h['stops']['sham']}. "
                f"The sham's comparison with the unchanged baseline {'passed' if h['passed'] else 'failed'} the registered tolerances."]
    if info['native_directions']:
        lines+=['','| Process | Arm | Direction | Source loss | Destination gain | Spatial margin | Baseline / edited focus stop | Final text equal |',
                '| --- | --- | --- | ---: | ---: | ---: | --- | --- |']
        for r in info['native_directions']:
            lines.append(f"| {r['worker']} | {r['arm']} | {r['direction']} | {r['loss']:.6f} | {r['gain']:.6f} | "
                         f"{r['margin']:.5g} | {r['baseline_stop']} / {r['native_stop']} | {r['final_text_equal']} |")
    lines+=['','[Machine-readable collection status](collection_status.json) · [All results and provenance](summary.json)']
    (output/'COLLECTION.md').write_text('\n'.join(lines)+'\n')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--job',required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    print(close(args.study.resolve(),args.job,args.output))
