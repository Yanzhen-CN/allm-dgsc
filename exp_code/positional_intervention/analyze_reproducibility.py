"""CPU-only comparisons for the fixed-device continuation diagnostic."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .analyze import read_json, write_json, sha256

FIELDS=('before','sampled','accepted','after','entropy','top_ids','top_probs','top_logits')
DISCRETE={'before','sampled','accepted','after','active','stop','done'}

def difference(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return dict(equal=False,shape_a=list(a.shape),shape_b=list(b.shape),dtype_a=str(a.dtype),dtype_b=str(b.dtype))
    same=np.equal(a,b)
    if np.issubdtype(a.dtype,np.floating):same|=np.isnan(a)&np.isnan(b)
    if np.all(same):return dict(equal=True)
    indices=np.argwhere(~same)
    result=dict(equal=False,unequal=int((~same).sum()),first_indices=indices[:12].tolist())
    if np.issubdtype(a.dtype,np.number):
        mask=np.isfinite(a)&np.isfinite(b)
        result['max_absolute_delta']=float(np.max(np.abs(a.astype(float)[mask]-b.astype(float)[mask]))) if mask.any() else None
    return result

def compare_event_files(first,second,focus=None,require_full=False):
    """Common recorded prefix; optional native-all-batch versus focus export."""
    with np.load(first,allow_pickle=False) as ar,np.load(second,allow_pickle=False) as br:
        a={k:ar[k] for k in ar.files};b={k:br[k] for k in br.files}
    asteps=a.get('step',a.get('step_indices'));bsteps=b.get('step',b.get('step_indices'))
    assert asteps is not None and bsteps is not None
    if list(asteps)!=list(range(len(asteps))) or list(bsteps)!=list(range(len(bsteps))):
        raise ValueError('Missing, duplicated or reordered continuation step')
    required=set(FIELDS+('active','stop'))
    if require_full and (not required.issubset(a) or not required.issubset(b)):
        raise ValueError('Incomplete full-batch event fields')
    compared=[f for f in FIELDS+('active','stop') if f in a and f in b]
    if require_full:
        if (set(a)^set(b))-{'position_offsets'}:
            raise ValueError('Mismatched full-batch event fields')
        compared=sorted((set(a)&set(b))-{'step','step_indices'})
    if not compared or not len(asteps) or not len(bsteps):raise ValueError('Empty event comparison')
    ai={int(s):i for i,s in enumerate(asteps)};bi={int(s):i for i,s in enumerate(bsteps)}
    rows=[]
    for step in sorted(set(ai)&set(bi)):
        for field in compared:
            x,y=a[field][ai[step]],b[field][bi[step]]
            if focus is not None:x=x[focus]
            delta=difference(x,y)
            if not delta['equal']:rows.append(dict(completed_step=step+1,field=field,**delta))
    return dict(equal=not rows,compared_fields=compared,common_steps=[s+1 for s in sorted(set(ai)&set(bi))],differences=rows,
        first_difference=rows[0] if rows else None,
        first_discrete_difference=next((r for r in rows if r['field'] in DISCRETE),None),
        only_first_steps=[s+1 for s in sorted(set(ai)-set(bi))],only_second_steps=[s+1 for s in sorted(set(bi)-set(ai))])

def keyed_observations(trace):
    return {(o['completed_step'],r['position'],r['token_id']):
        {k:v for k,v in r.items() if k!='phase'} for o in trace if o['phase']!='after_edit' for r in o['records']}

def audit_saved(output,root):
    output.mkdir(parents=True,exist_ok=False)
    manifest=read_json(root/'outputs/direction2-recovery-h100-14048218/recovery/recovery_manifest.json')
    report=dict(scope='Saved-data audit only; no new generation or causal attribution.',items={})
    for name,record in manifest['items'].items():
        if record['status']!='complete':continue
        source=Path(record['source']);worker=read_json(source/'manifest.json');r=worker['items'][name]
        attempt=source/'attempts'/r['attempt'];probe=source/r['probe_path']
        native=attempt/'mbpp_gate/native_events.npz';debugger=attempt/'mbpp_gate/debugger_events.npz'
        result=dict(source=str(source),identity_sha256=record['identity_sha256'],
            native_vs_probe_baseline=compare_event_files(native,probe/'baseline/mbpp-277.npz',focus=2),
            gated_debugger_vs_probe_baseline=compare_event_files(debugger,probe/'baseline/mbpp-277.npz',focus=2),
            native_vs_gated_debugger=compare_event_files(native,debugger),
            inputs={str(p):sha256(p) for p in (native,debugger,probe/'baseline/mbpp-277.npz')})
        report['items'][name]=result
        write_json(output/'audit.json',report)
        print('SAVED_AUDIT',name,json.dumps({k:v['first_difference'] for k,v in result.items() if isinstance(v,dict) and 'first_difference' in v}),flush=True)
    rows=[dict(item=name,comparison=kind,**row) for name,item in report['items'].items()
        for kind,result in item.items() if isinstance(result,dict) and 'differences' in result for row in result['differences']]
    if rows:
        with (output/'differences.csv').open('w',newline='') as f:
            keys=sorted({k for row in rows for k in row});w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    # Separate processes on the same GPU; recorded gate operation sequences agree.
    names=('t2_quote_full','t2_return_full')
    paths=[Path(next(p for p in report['items'][name]['inputs'] if p.endswith('/native_events.npz'))) for name in names]
    report['historical_h100_cross_process']=dict(first=names[0],second=names[1],
        native_events=compare_event_files(*paths,require_full=True),
        full_step2_identity_equal=read_json(paths[0].parent/'prefill_2_full_identity.json')==read_json(paths[1].parent/'prefill_2_full_identity.json'),
        scope='Historical native-gate events across two processes on the same GPU; recorded gate operation sequences agree, executable byte identities were not saved.')
    plot_event_comparison(*paths,output/'historical_h100_event_differences.png')
    write_json(output/'audit.json',report)
    return report

def plot_event_comparison(first,second,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(first) as a,np.load(second) as b:
        count=min(len(a['step']),len(b['step']))
        metrics=[('Sampled token differences','sampled',False),('Acceptance-mask differences','accepted',False),
                 ('Post-step canvas differences','after',False),('Maximum entropy difference','entropy',True)]
        fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
        for ax,(title,key,numeric) in zip(axes.flat,metrics):
            values=np.abs(a[key][:count].astype(float)-b[key][:count].astype(float)) if numeric else a[key][:count]!=b[key][:count]
            values=(values.max(axis=-1) if numeric else values.sum(axis=-1)).T
            im=ax.imshow(values,aspect='auto',origin='lower',interpolation='nearest')
            ax.set_title(title);ax.set_xlabel('Completed native step');ax.set_ylabel('Original batch index')
            ax.set_xticks(range(count),range(1,count+1));ax.set_yticks(range(values.shape[0]));fig.colorbar(im,ax=ax)
        fig.suptitle('Historical H100 processes: matched seed/batch, separate execution histories\nCommon recorded prefix; later missing steps are censored')
        fig.savefig(output,dpi=180);plt.close(fig)

def validate_worker_artifacts(path):
    report=read_json(path/'worker.json')
    if report.get('status')!='passed' or not report.get('artifacts'):raise ValueError('Worker is not validated complete')
    for relative,expected in report['artifacts'].items():
        file=(path/relative).resolve()
        if not file.is_relative_to(path.resolve()) or not file.is_file() or sha256(file)!=expected:
            raise ValueError('Worker artifact missing or changed: '+relative)
    controls=read_json(path/'controls/controls.json')
    if controls.get('status')!='passed' or not controls.get('checks') or not all(controls['checks'].values()):
        raise ValueError('Worker controls did not pass')
    if not all(controls.get(k) for k in ('restored_state','restored_cache','restored_trace')):
        raise ValueError('Worker restoration did not pass')
    if report.get('native_gate')!='passed' or report.get('mbpp_gate')!='passed' or report.get('weight_load_attempts')!=1:
        raise ValueError('Worker native gates or weight load count invalid')
    return report

def changed_paths(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return [p for k in sorted(set(a)|set(b)) for p in changed_paths(a.get(k),b.get(k),prefix+'/'+str(k))]
    return [] if a==b else [prefix]

def compare_runs(paths,output):
    output.mkdir(parents=True,exist_ok=False)
    if not paths:raise ValueError('No validated workers supplied')
    reports=[validate_worker_artifacts(p) for p in paths]
    for report in reports[1:]:
        if report['source_sha256']!=reports[0]['source_sha256'] or report['hardware']['nvidia_smi']!=reports[0]['hardware']['nvidia_smi']:
            raise ValueError('Fresh processes must have identical source and physical GPU')
        for key in ('python','executable','dependencies','flags','module_origins'):
            if report['environment'][key]!=reports[0]['environment'][key]:raise ValueError('Fresh process environment differs: '+key)
    reference=paths[0];pairs=[]
    for other in paths[1:]:
        af=read_json(reference/'controls/instrumented/fingerprints.json');bf=read_json(other/'controls/instrumented/fingerprints.json')
        common={f['step']:f for f in af}.keys() & {f['step']:f for f in bf}.keys()
        fingerprints=[dict(completed_step=s,changed_paths=changed_paths(next(f for f in af if f['step']==s),next(f for f in bf if f['step']==s))) for s in sorted(common)]
        pair=dict(first=str(reference),second=str(other),
            breakpoint_equal=read_json(reference/'controls/breakpoint_identity.json')==read_json(other/'controls/breakpoint_identity.json'),
            baseline_events=compare_event_files(reference/'controls/baseline/events.npz',other/'controls/baseline/events.npz',require_full=True),
            fingerprints_equal=af==bf,fingerprint_differences=[f for f in fingerprints if f['changed_paths']],
            observed_values_equal=keyed_observations(read_json(reference/'controls/baseline/position_trace.json'))==keyed_observations(read_json(other/'controls/baseline/position_trace.json')))
        pairs.append(pair)
    result=dict(processes=[str(p) for p in paths],process_count=len(paths),independent_examples=1,
        all_three_complete=len(paths)==3,
        exact_reproducibility=len(paths)==3 and all(p['breakpoint_equal'] and p['baseline_events']['equal'] and p['fingerprints_equal'] and p['observed_values_equal'] for p in pairs),pairs=pairs)
    write_json(output/'comparison.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-saved',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='*')
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    if a.audit_saved:audit_saved(a.output,root)
    else:compare_runs(a.runs,a.output)
if __name__=='__main__':main()
