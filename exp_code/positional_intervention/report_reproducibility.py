"""Unattended CPU report for completed, failed or interrupted diagnostic collection.

Raw collection files are read only. Use a new analysis directory for each report.
Scheduler snapshots may still say RUNNING when this runs inside the batch job.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import numpy as np
from .analyze import read_json,write_json,write_csv,sha256
from .analyze_reproducibility import validate_worker_artifacts,compare_runs,compare_event_files,keyed_observations


def scheduler_snapshot(job_id):
    if not job_id:return {'status':'unavailable'}
    try:
        result=subprocess.run(['sacct','-X','-j',str(job_id),'-n','-P',
            '--format=JobIDRaw,State,ExitCode,Start,End,Elapsed,NodeList'],capture_output=True,text=True,timeout=15)
        return dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
            note='Snapshot during reporting; RUNNING is possible before the batch exits.')
    except (OSError,subprocess.SubprocessError) as error:return {'error':repr(error)}


def plots(first,second,output,label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(first/'controls/baseline/events.npz') as ar,np.load(second/'controls/baseline/events.npz') as br:
        count=min(len(ar['step']),len(br['step']))
        active=ar['active'][:count]&br['active'][:count]
        fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
        for ax,key,title in zip(axes,('sampled','accepted','after'),('Sampled IDs','Acceptance mask','Callback canvas')):
            values=np.sum(ar[key][:count]!=br[key][:count],axis=-1).astype(float)
            values[~active]=np.nan
            cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd')
            im=ax.imshow(values.T,aspect='auto',origin='lower',cmap=cmap,interpolation='nearest')
            ax.set_xticks(range(count),range(1,count+1));ax.set_yticks(range(values.shape[1]))
            ax.set_xlabel('Completed step');ax.set_ylabel('Original batch index');ax.set_title(title)
            fig.colorbar(im,ax=ax,label='Differing positions')
        fig.suptitle(label+'; common prefix only, gray = inactive')
        fig.savefig(output/'active_event_differences.png',dpi=160);plt.close(fig)
    ta=keyed_observations(read_json(first/'controls/baseline/position_trace.json'))
    tb=keyed_observations(read_json(second/'controls/baseline/position_trace.json'))
    rows=[dict(completed_step=k[0],position=k[1],token_id=k[2],first=ta[k]['probability'],
        second=tb[k]['probability'],delta=tb[k]['probability']-ta[k]['probability']) for k in sorted(ta.keys()&tb.keys())]
    if rows:write_csv(output/'watched_probability_deltas.csv',rows)
    steps=sorted({r['completed_step'] for r in rows})
    fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
    for ax,token in zip(axes.flat,(12234,2060,642,107)):
        values=np.array([[tb[s,p,token]['probability']-ta[s,p,token]['probability'] for p in range(36,50)] for s in steps])
        scale=float(np.max(np.abs(values))) or 1.
        im=ax.imshow(values,aspect='auto',origin='lower',cmap='RdBu_r',vmin=-scale,vmax=scale,interpolation='nearest')
        ax.set_title(f'Token {token}');ax.set_xticks(range(14),range(36,50));ax.set_yticks(range(len(steps)),steps)
        ax.set_xlabel('Canvas position');ax.set_ylabel('Completed step');fig.colorbar(im,ax=ax)
    fig.suptitle(label+'; second minus first baseline probability, common observations only')
    fig.savefig(output/'watched_probability_differences.png',dpi=160);plt.close(fig)


def report_run(run,freeze,output,collection_exit_code,signal_name='none'):
    run,freeze,output=Path(run),Path(freeze),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    frozen=read_json(freeze)
    supervisor=read_json(run/'supervisor.json') if (run/'supervisor.json').is_file() else {'status':'not_started'}
    loading=read_json(run/'loading/loading_validation.json') if (run/'loading/loading_validation.json').is_file() else {'status':'not_started'}
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),run=str(run.resolve()),
        source_sha256=frozen['source_sha256'],collection_exit_code=collection_exit_code,signal=signal_name,
        supervisor_status=supervisor.get('status'),job_id=supervisor.get('job_id'),
        loading_status=loading.get('status'),native_generation_passed=loading.get('generation_passed',False),
        processes={},primary_planned=3,primary_validated=0,independent_examples=1,nonzero_research_interventions=0,
        raw_records_preserved=True,limitations=['One MBPP277 case/seed; technical process replicates are not independent examples.',
            'Primary comparisons cover the observed focus continuation; later native batch events are supplementary.',
            'Missing post-stop steps are censored. This is not a latency benchmark or full-response MBPP accuracy.'])
    valid=[]
    for index,name in enumerate(('process_1','process_2','process_3','order_check'),1):
        folder=run/name;file=folder/'worker.json'
        item={'status':'not_started','path':str(folder.resolve())}
        if file.is_file():
            try:
                worker=read_json(file);item.update(raw_status=worker.get('status'),worker_sha256=sha256(file),
                    status=worker.get('status','invalid'),error=worker.get('error'))
                if item['status']=='running':item['status']='interrupted_or_incomplete'
                if item['status']=='passed':
                    validate_worker_artifacts(folder)
                    if worker.get('source_sha256')!=frozen['source_sha256']:raise ValueError('Worker source identity differs from freeze')
                    if worker.get('index')!=index or worker.get('mode')!=('order' if name=='order_check' else 'primary'):
                        raise ValueError('Worker process identity differs')
                    if loading.get('status')!='passed' or loading.get('generation_passed') is not True:
                        raise ValueError('Missing loading/native-generation prerequisite')
                    controls=read_json(folder/'controls/controls.json')
                    expected={'order_a','order_b','order_a_repeat'} if name=='order_check' else {'baseline','instrumented','noop','repeat_baseline'}
                    if set(controls['branches'])!=expected:raise ValueError('Incomplete control set')
                    item.update(artifact_hashes_verified=True,controls=controls)
                    if name=='order_check':item['order_b_comparison']=read_json(folder/'controls/order_b/reference_comparison.json')
                    else:valid.append(folder)
            except Exception as error:item.update(status='validation_failed',error=repr(error))
        result['processes'][name]=item
    result['primary_validated']=len(valid)
    if valid:
        result['comparison']=compare_runs(valid,output/'comparison')
        result['supplementary_native_full_batch']=[]
        result['final_focus_output_comparisons']=[]
        for other in valid[1:]:
            pairdir=output/('pair_'+valid[0].name+'_'+other.name);pairdir.mkdir()
            comparison=compare_event_files(valid[0]/'mbpp_gate/native_events.npz',other/'mbpp_gate/native_events.npz',require_full=True)
            write_json(pairdir/'native_full_batch.json',comparison)
            result['supplementary_native_full_batch'].append(dict(first=valid[0].name,second=other.name,comparison=comparison))
            a=read_json(valid[0]/'controls/baseline/branch.json');b=read_json(other/'controls/baseline/branch.json')
            with np.load(valid[0]/'controls/baseline/events.npz') as x,np.load(other/'controls/baseline/events.npz') as y:
                positions=np.flatnonzero(x['after'][-1,2]!=y['after'][-1,2]).tolist()
            result['final_focus_output_comparisons'].append(dict(first=valid[0].name,second=other.name,
                decoded_canvas_equal=a['decoded_canvas']==b['decoded_canvas'],different_positions=positions,
                first_stop=a['completed_step'],second_stop=b['completed_step'],
                both_focus_stopped=a['focus_stopped'] and b['focus_stopped']))
            plots(valid[0],other,pairdir,valid[0].name+' versus '+other.name)
    result['status']='complete' if collection_exit_code==0 and supervisor.get('status')=='complete' and len(valid)==3 and all(
        p['status'] in ('passed','not_started') for p in result['processes'].values()) else 'incomplete_or_failed'
    result['scheduler_snapshot']=scheduler_snapshot(result['job_id'])
    write_json(output/'summary.json',result)
    lines=['# Direction 2 fixed-H100 baseline diagnostic','',
        f"Collection assessment: **{result['status']}**. Validated primary processes: **{len(valid)}/3**. Collection exit code: {collection_exit_code}.",
        f"Supervisor status: `{result['supervisor_status']}`. Loading: `{result['loading_status']}`. Native generation passed: `{result['native_generation_passed']}`.",
        'The scheduler snapshot was taken during reporting and may still say RUNNING before the batch exits; inspect sacct for terminal accounting.','',
        '| Process | Status | Observed baseline stop / follow-ups |','|---|---|---|']
    for name,item in result['processes'].items():
        branches=item.get('controls',{}).get('branches',{});base=branches.get('baseline',branches.get('order_a'))
        stop=f"{base['completed_step']} / {base['observed_followups']} ({base['stop_reason']})" if base else 'not validated'
        lines.append(f"| {name} | {item['status']} | {stop} |")
    lines+=['','Only passed workers with verified artifact hashes, native/MBPP prerequisites and restoration enter comparisons.',
        'Each primary process contains baseline, instrumented baseline, exact zero-dose and repeated-baseline controls. Check summary.json for every saved control result.','']
    if len(valid)<3:lines.append('The planned three-process diagnostic is incomplete. Do not infer reproducibility from missing processes.')
    if 'comparison' in result:
        comparison=result['comparison'];lines.append(f"Exact primary reproducibility across all three: **{comparison['exact_reproducibility']}** (three complete processes are required).")
        for pair in comparison['pairs']:
            fingerprint=next(iter(pair['fingerprint_differences']),None)
            lines.extend(['',f"Pair `{Path(pair['first']).name}` / `{Path(pair['second']).name}`:",
                f"- Full breakpoint equality: {pair['breakpoint_equal']}; instrumented per-step fingerprints equal: {pair['fingerprints_equal']}.",
                f"- First fingerprint difference step: {fingerprint['completed_step'] if fingerprint else 'none in common observations'}.",
                f"- First saved event difference: {json.dumps(pair['baseline_events']['first_difference'])}.",
                f"- First discrete event difference: {json.dumps(pair['baseline_events']['first_discrete_difference'])}.",
                f"- Watched probability/observation equality: {pair['observed_values_equal']}."])
        for pair in result['final_focus_output_comparisons']:
            lines.append(f"Final focus comparison {pair['first']} / {pair['second']}: {len(pair['different_positions'])} differing IDs; decoded equality {pair['decoded_canvas_equal']}; observed stops {pair['first_stop']} / {pair['second_stop']}.")
        for pair in result['supplementary_native_full_batch']:
            comparison=pair['comparison']
            lines.append(f"Supplementary native batch trace {pair['first']} / {pair['second']}: exact equality {comparison['equal']}; first raw event difference {json.dumps(comparison['first_difference'])}. These raw fields include inactive callback predictions, which are not continued responses.")
        for pairdir in sorted(output.glob('pair_*')):
            lines.extend(['',f"![Active event differences]({pairdir.name}/active_event_differences.png)",
                f"![Watched probabilities]({pairdir.name}/watched_probability_differences.png)"])
    order=result['processes']['order_check']
    if order['status']=='passed':
        lines+=['',f"Optional A/B/A control: B event equality {order['order_b_comparison']['equal']}; B final-state equality {order['order_b_comparison']['final_state_equal']}; keyed observations equal {order['order_b_comparison']['keyed_observations_equal']}. A-repeat and restoration passed."]
    lines+=['','No nonzero intervention was collected. This diagnostic does not establish positional following, speedup or full-response accuracy.',*result['limitations'],'',
        'Next: finish the same protocol if incomplete; if trajectories drift, localize the first full-state divergence before adding intervention conditions. If reproducible here, separately plan a paired full-quote replication/timing study with matched warm-up and full-batch stopping.','']
    (output/'REPORT.md').write_text('\n'.join(lines))
    write_json(output/'artifact_manifest.json',{str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--collection-exit-code',type=int,required=True);p.add_argument('--signal',default='none')
    args=p.parse_args();result=report_run(args.run,args.freeze,args.output,args.collection_exit_code,args.signal)
    print('REPRO_REPORT',json.dumps(dict(status=result['status'],primary_validated=result['primary_validated'],path=str(args.output))),flush=True)
    return 0 if result['status']=='complete' else 1

if __name__=='__main__':raise SystemExit(main())
