"""CPU-only validation and comparisons for the fixed first-step diagnostic."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from itertools import combinations
import json
from pathlib import Path
import traceback
import numpy as np
from .analyze import read_json,write_json,write_csv,sha256
from .analyze_reproducibility import validate_worker_artifacts,changed_paths,compare_event_files
from .report_reproducibility import report_run


def validate_early_worker(path,source_sha256=None):
    worker=validate_worker_artifacts(path)
    if source_sha256 is not None and worker['source_sha256']!=source_sha256:
        raise ValueError('Foreign worker source identity')
    controls=read_json(path/'early/controls.json')
    if worker.get('early_controls')!='passed' or controls.get('status')!='passed' or not controls.get('checks') or not all(controls['checks'].values()):
        raise ValueError('Early controls incomplete or failed')
    if set(controls['branches'])!={'baseline','instrumented','repeat_baseline'}:
        raise ValueError('Incomplete early branches')
    if not all(controls.get(k) for k in ('restored_state','restored_cache','restored_trace')):
        raise ValueError('Early restoration failed')
    weights=read_json(path/'weights/identity.json')
    if not weights.get('leaves') or read_json(path/'weights/progress.json').get('status')!='complete':
        raise ValueError('Restored weight hashes incomplete')
    if sha256(path/'weights/identity.json')!=worker['restored_weights_sha256']:
        raise ValueError('Restored weight identity differs from worker')
    stop=controls['branches']['instrumented']['completed_step']
    if stop not in (1,2):raise ValueError('Unexpected early observation horizon')
    for step in range(stop+1):
        capture=path/f'early/instrumented/step_{step}'
        identity=read_json(capture/'identity.json')
        if identity['step']!=step:raise ValueError('Early captured state step mismatch')
        metadata=read_json(capture/'capture.json')
        if metadata['completed_step']!=step:raise ValueError('Early capture metadata step mismatch')
        if step and not all((capture/p).is_file() for p in ('prediction_rows.npz','acceptance.npz','acceptance.csv')):
            raise ValueError('Missing early prediction/acceptance evidence')
    return worker


def compare_early(first,second,output,make_plots=True):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    weights_a=read_json(first/'weights/identity.json');weights_b=read_json(second/'weights/identity.json')
    pair=dict(first=str(first),second=str(second),
        input_differences=changed_paths(read_json(first/'case.json'),read_json(second/'case.json')),
        weight_differences=changed_paths(weights_a,weights_b),steps=[],rows=[],
        early_events=compare_event_files(first/'early/baseline/events.npz',second/'early/baseline/events.npz',require_full=True))
    for step in (0,1,2):
        af=first/f'early/instrumented/step_{step}';bf=second/f'early/instrumented/step_{step}'
        if not (af/'identity.json').is_file() or not (bf/'identity.json').is_file():
            pair['steps'].append(dict(completed_step=step,status='unobserved_in_one_or_both'));continue
        a=read_json(af/'identity.json');b=read_json(bf/'identity.json')
        changes={key:changed_paths(a[key],b[key]) for key in a if a[key]!=b[key]}
        pair['steps'].append(dict(completed_step=step,status='compared',equal=not changes,changed=changes))
        if step:
            with np.load(af/'prediction_rows.npz') as ar,np.load(bf/'prediction_rows.npz') as br:
                if not np.array_equal(ar['positions'],br['positions']) or ar['logits'].shape!=br['logits'].shape:
                    raise ValueError('Capture row scope differs')
                for batch in range(ar['logits'].shape[0]):
                    for j,pos in enumerate(ar['positions']):
                        x,y=ar['logits'][batch,j],br['logits'][batch,j]
                        both=np.isfinite(x)&np.isfinite(y);delta=np.abs(x[both].astype(float)-y[both].astype(float))
                        pair['rows'].append(dict(completed_step=step,batch=batch,position=int(pos),
                            vocabulary_size=len(x),finite_pairs=int(both.sum()),finite_mask_differences=int(np.count_nonzero(np.isfinite(x)!=np.isfinite(y))),
                            unequal_finite=int(np.count_nonzero(delta)),max_absolute_delta=float(delta.max()) if delta.size else None,
                            mean_absolute_delta=float(delta.mean()) if delta.size else None))
    if pair['input_differences']:stage='inputs'
    elif pair['weight_differences']:stage='restored_weights'
    else:
        first_changed=next((s for s in pair['steps'] if s.get('equal') is False),None)
        stage='post_prefill' if first_changed and first_changed['completed_step']==0 else f"native_step_{first_changed['completed_step']}" if first_changed else 'none_in_saved_early_states'
    pair['earliest_saved_divergence']=stage
    pair['compiler_comparison']={}
    for filename in ('compilation_settings.json','compiler/compilation.json'):
        a=read_json(first/filename);b=read_json(second/filename)
        pair['compiler_comparison'][filename]=dict(equal=a==b,changed_paths=changed_paths(a,b),
            caveat='Post-collection IR text equality/difference is not proof of executed binary equality or a causal explanation.')
    write_json(output/'comparison.json',pair)
    if pair['rows']:write_csv(output/'prediction_row_differences.csv',pair['rows'])
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with np.load(first/'early/baseline/events.npz') as a,np.load(second/'early/baseline/events.npz') as b:
            count=min(len(a['step']),len(b['step']))
            fig,axes=plt.subplots(count,3,figsize=(13,2.7*count),squeeze=False,constrained_layout=True)
            for i in range(count):
                active=a['active'][i]&b['active'][i]
                for ax,key in zip(axes[i],('entropy','sampled','accepted')):
                    values=b[key][i].astype(float)-a[key][i].astype(float) if key=='entropy' else (a[key][i]!=b[key][i]).astype(float)
                    values[~active]=np.nan
                    cmap=plt.get_cmap('RdBu_r' if key=='entropy' else 'viridis').copy();cmap.set_bad('#dddddd')
                    kwargs={}
                    if key=='entropy':
                        bound=float(np.nanmax(np.abs(values))) or 1.;kwargs=dict(vmin=-bound,vmax=bound)
                    else:kwargs=dict(vmin=0,vmax=1)
                    im=ax.imshow(values,aspect='auto',interpolation='nearest',origin='lower',cmap=cmap,**kwargs)
                    ax.set_title(f'Step {i+1}: '+('entropy second − first' if key=='entropy' else key+' differs'))
                    ax.set_xlabel('Canvas position');ax.set_ylabel('Original batch index');fig.colorbar(im,ax=ax)
            fig.suptitle(first.name+' versus '+second.name+'; gray = inactive')
            fig.savefig(output/'first_steps.png',dpi=160);plt.close(fig)
    return pair


def analyze(run,freeze,output,collection_exit_code,signal_name='none'):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    frozen=read_json(freeze)
    summary=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='incomplete_or_failed',
        source_sha256=frozen['source_sha256'],collection_exit_code=collection_exit_code,signal=signal_name,
        processes={},pairs=[],primary_planned=3,primary_validated=0,independent_examples=1,nonzero_interventions=0)
    try:
        continuation=report_run(run,freeze,output/'continuation',collection_exit_code,signal_name)
        summary['continuation_status']=continuation['status']
        paths=[]
        for index in range(1,4):
            path=run/f'process_{index}';item=dict(status='not_started')
            if (path/'worker.json').is_file():
                worker=read_json(path/'worker.json');item['raw_status']=worker.get('status')
                try:
                    validate_early_worker(path,frozen['source_sha256'])
                    item.update(status='passed',artifact_hashes_verified=True,
                        early_controls=read_json(path/'early/controls.json'),compiler_inspection=worker.get('compiler_inspection'))
                    paths.append(path)
                except Exception as error:item.update(status='unvalidated_or_incomplete',error=repr(error))
            summary['processes'][path.name]=item
        summary['primary_validated']=len(paths)
        for first,second in combinations(paths,2):
            pair=compare_early(first,second,output/(first.name+'_vs_'+second.name))
            summary['pairs'].append(pair)
        summary['status']='complete' if len(paths)==3 and continuation['status']=='complete' else 'incomplete_or_failed'
    except Exception as error:summary.update(error=repr(error),traceback=traceback.format_exc())
    write_json(output/'summary.json',summary)
    lines=['# Direction 2 first-step diagnostic','',
        f"Assessment: **{summary['status']}**; validated primary processes **{summary['primary_validated']}/3**; collection exit {collection_exit_code}.",
        'Loading/native generation, native/MBPP gates, early observation neutrality, continuation controls and restoration are prerequisites for a validated worker.',
        'Each process loads weights once. This is one case/seed with technical process replicates and no nonzero interventions.','']
    if summary.get('error'):lines+=['Reporting error: `'+summary['error']+'`. Raw records are preserved.','']
    for pair in summary['pairs']:
        first,second=Path(pair['first']).name,Path(pair['second']).name
        lines.extend([f'## {first} / {second}','',
            f"Earliest saved divergence: **{pair['earliest_saved_divergence']}**. Input identity differences: {len(pair['input_differences'])}; restored-weight identity differences: {len(pair['weight_differences'])}.",
            f"First saved early event difference: `{json.dumps(pair['early_events']['first_difference'])}`.",
            f'![Early differences]({first}_vs_{second}/first_steps.png)',''])
    lines.extend(['## Interpretation limits','',
        'The step-0 capture brackets the original prefill; step-1 and step-2 hashes cover the native prediction logits, SC embeddings, RNG, canvas, masks, cache and trace. Prediction row files use float32 to represent the original stored BF16 values exactly; they add no forward pass or temperature operation.',
        'Entropy ranks are reconstructed by stable CPU sorting of saved native entropy. Float64 host cumulative prefixes are explicitly diagnostic, not bitwise native GPU sums. Native accepted/sample/renoise decisions are saved separately.',
        'Compilation settings are unchanged. IR inspection occurs after the observations. IR hashes may contain generated names and do not prove executed binary identity or establish an autotuning cause.',
        'The continuation report compares the last observed probe canvases. A branch still active at its five-follow-up horizon is censored, not a native final output. Native-gate traces separately record later stops. No latency improvement or full-response benchmark accuracy is claimed.',
        '[Continuation report and plots](continuation/REPORT.md)','',
        'Next decision: if restored weights or prefill differ, investigate that earliest stage; if they agree and step-1 predictions differ, investigate the native first evaluation and its compiled execution. Do not attribute a cause from text-IR differences alone. If this bounded attempt does not reproduce drift, report that limit and use paired process-specific baselines for a separately planned replication rather than declaring global determinism.',''])
    (output/'REPORT.md').write_text('\n'.join(lines))
    write_json(output/'artifact_manifest.json',{str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p!=output/'artifact_manifest.json'})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--collection-exit-code',type=int,required=True)
    p.add_argument('--signal',default='none');args=p.parse_args()
    result=analyze(args.run,args.freeze,args.output,args.collection_exit_code,args.signal)
    print('EARLY_REPORT',json.dumps(dict(status=result['status'],primary_validated=result['primary_validated'],path=str(args.output))),flush=True)
    return 0 if result['status']=='complete' else 1

if __name__=='__main__':raise SystemExit(main())
