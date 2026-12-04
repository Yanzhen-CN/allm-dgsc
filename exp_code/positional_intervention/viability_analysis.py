"""CPU checks for dose-matched probes and archived unmatched-dose comparisons."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .analyze import analyze_probe, read_json, require, sha256, validate_probe, write_csv, write_json
from .analyze_reproducibility import FIELDS, compare_event_files
from .run_batch import ROOT
from .viability_math import calibrate, dose_metrics, paired_spatial, select_arm


def prediction(trace, step):
    return next(o for o in trace if o['phase']=='next_model_prediction' and o['completed_step']==step)


def validate_pair(folder, site, plan, config, native, focus, seed, case_id):
    """Both repeat-controlled effects use the forward branch of an oppositely oriented probe."""
    observations, doses, results, baseline_identity = {}, [], {}, None
    first_npz = None
    for name, src, dst in [('right',site['left'],site['right']),('left',site['right'],site['left'])]:
        path = folder/name
        evidence = analyze_probe(path,folder/(name+'_analysis'))
        report = evidence['report']
        require(all(report[k] for k in ('restored_base_state','restored_base_trace','restored_cache_identity'))
                and report['case_id']==case_id and report['focus']==focus and report['seed']==seed
                and report['horizon']==config['horizon'] and report['base_completed_step']==config['step'],
                'Probe identity or restoration failed')
        require(all(all(v.values()) for v in evidence['saved_controls'].values()),'Paired saved controls failed')
        baseline = read_json(path/'baseline/position_trace.json')
        edited = read_json(path/'forward/position_trace.json')
        bp = read_json(path/'baseline/full_state_identity.json')
        q = path/'baseline'/(case_id.replace(':','-')+'.npz')
        end = report['branches']['baseline']['completed_step']
        parity = compare_event_files(native/'native_events.npz',q,focus=focus)
        require(parity['equal'] and set(parity['compared_fields'])==set(FIELDS) and
                parity['common_steps']==list(range(1,end+1)) and not parity['only_second_steps'], 'Probe and native disagree')
        write_json(folder/(name+'_native_comparison.json'),parity)
        base_branch, branch = (evidence['branches'][key] for key in ('baseline','forward'))
        stop = read_json(native/'gate.json')['focus_stop_step']
        reached = stop is not None and stop<=end
        require(reached==base_branch['focus_stopped'] and (not reached or stop==end),'Native focus stop differs')
        if first_npz is None:
            observations['baseline']=prediction(baseline,config['step']+1)
            baseline_identity=(bp,baseline,base_branch)
            first_npz=q
        else:
            with np.load(first_npz) as a, np.load(q) as b:
                require(set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files),
                        'Opposite probes have different baseline exports')
            require(baseline_identity==(bp,baseline,base_branch),'Opposite probes have different full baseline evidence')
        observations[name]=prediction(edited,config['step']+1)
        edit=report['branches']['forward']['edit']
        require((edit['source_position'],edit['target_position'],edit['token_id'],edit['fraction'])==
                (src,dst,site['token'],plan[name]['fraction']), 'Foreign dose or direction')
        dose=dict(loss=edit['actual_source_loss'],gain=edit['actual_destination_gain'],request=edit['requested_delta'])
        doses.append(dose)
        require(all(abs(dose[k]-plan[name][k])<1e-7 for k in dose),'Stored edit differs from baseline calibration')
        with np.load(q) as base, np.load(path/'forward'/q.name) as test:
            last_diff=np.flatnonzero(base['after'][-1]!=test['after'][-1]).tolist()
        both = base_branch['focus_stopped'] and branch['focus_stopped']
        step3 = next(r for r in evidence['canvas_changes'] if r['branch']=='forward'
                     and r.get('region')=='unedited_window' and r['completed_step']==config['step']+1)
        offsets = [r for r in evidence['metrics'] if r['branch']=='forward' and
                   r['region']=='all' and r['token_id']==site['token'] and r['phase']=='next_model_prediction']
        results[name]=dict(**dose, fraction=edit['fraction'], source_error=dose['loss']-dose['request'],
                       destination_error=dose['gain']-dose['request'],baseline=base_branch,branch=branch,
                       final_text_equal=branch['decoded_equal_baseline'] if both else None,
                       final_token_changes=last_diff if both else None, last_observed_token_changes=last_diff,
                       step3_unedited=step3, matched_anchor_moments=offsets,controls=evidence['saved_controls'],
                       raw_file_hashes=evidence['input_sha256'],all_branch_stops=
                       {k:b['completed_step'] for k,b in report['branches'].items()})
    metrics=dose_metrics(doses,plan['nominal'],config['dose'])
    require(metrics['eligible'],'Observed physical pair was not dose matched')
    spatial=paired_spatial(observations,site,config)
    result=dict(status='complete',case_id=case_id,focus=focus,seed=seed,site=site,dose=metrics,
                nominal=plan['nominal'],directions=results,spatial=spatial)
    write_json(folder/'paired_result.json',result)
    return result


def archive_experiment(study):
    from gemma import gm
    config=read_json(study/'plan.json')['config']
    previous=ROOT/config['previous_study']
    old=previous/'job-14229213'
    root=study/'archived_analysis'
    root.mkdir()
    run_config=read_json(ROOT/read_json(ROOT/config['pilot'])['run_config'])
    tokenizer=gm.text.Gemma4Tokenizer(path=str(Path(run_config['checkpoint'])/'tokenizer.model'))
    cache, predictions, probes = {},{},{}
    for name,block in read_json(old/'status.json')['primary'].items():
        attempt=next((old/name/'attempts').iterdir())
        source=attempt/'mbpp_gate/prefill_2_watched_rows.npz'
        require(sha256(source)==block['gate_hashes'][str(source.relative_to(old/name))], 'Archived breakpoint changed')
        with np.load(source) as saved:
            logits=saved['sc_logits']
            canvas=saved['canvas'][2]
            key=hashlib.sha256(logits.tobytes()+canvas.tobytes()).hexdigest()
            if key not in cache:
                cache[key]={}
                for arm in config['arms']:
                    site=select_arm(logits,canvas,config,arm,lambda t:tokenizer.decode([t]))
                    entry={'site':site}
                    if site['eligible']:
                        i=site['left']-config['lexical']['search_rows'][0]
                        dtype=read_json(attempt/'mbpp_gate/prefill_2_full_identity.json')['state']['leaves']["['sc_logits']"]['dtype']
                        entry['calibration']=calibrate(logits[i:i+2],site['token'],dtype,config['dose'])
                    cache[key][arm]=entry
        predictions[name]={'focus_window_and_canvas_sha256':key,'predicted':cache[key]}
        probes['prior_'+name]=Path(block['probe'])
    recovery=read_json(ROOT/'outputs/direction2-recovery-h100-14048218/recovery/recovery_manifest.json')
    for item,rec in recovery['items'].items():
        if rec['status']=='complete':
            probes['pilot_'+item]=Path(rec['source'])/rec['probe_path']
    probes['manual_quote_half']=ROOT/'outputs/position-pilot-20261120-175225/posprobe-1795216132241328508'
    write_json(root/'baseline_calibration.json',predictions)
    output={}
    for label,path in probes.items():
        report,_,traces,_,controls=validate_probe(path)
        step=report['base_completed_step']
        neighbors=[t for t in report['watched_tokens'] if t!=report['anchor_token_id']]
        site=dict(left=report['source_position'],token=report['anchor_token_id'],neighbors=neighbors)
        frames={key:prediction(traces[name],step+1) for key,name in [
            ('baseline','baseline'),('right','forward'),('left','reverse')]}
        spatial=paired_spatial(frames,site,{**config,'step':step})
        output[label]=dict(source=str(path),report_sha256=sha256(path/'position_report.json'),controls=controls,
                           right_gain=report['branches']['forward']['edit']['actual_destination_gain'],
                           left_gain=report['branches']['reverse']['edit']['actual_destination_gain'],spatial=spatial)
    write_json(root/'archived_responses.json',output)
    write_csv(root/'archived_responses.csv',[dict(item=k,right_gain=v['right_gain'],left_gain=v['left_gain'],
              **{a:v['spatial'][a] for a in ('pooled_both','coherent','odd_rms','shared_rms','odd_gradient_cosine')}) for k,v in output.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    args=parser.parse_args()
    archive_experiment(args.study.resolve())
