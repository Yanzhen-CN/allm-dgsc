"""Produce the matched-dose, historical response and BF16 dose-fidelity figures."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.direction2_archive_paths import archived_output
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_csv, write_json
from exp_code.positional_intervention.run_batch import ROOT


def projection_rows(data):
    return [dict(arm=a,method=m,direction=d,**v[d],zero_relative_to_baseline=v['zero_relative_to_baseline'])
            for a,case in data['arms'].items() for m,v in case['projection'].items() for d in ('right','left')]


def followup_changes(base_path, test_path, label, site):
    def predictions(path):
        return {r['completed_step']:r for r in read_json(path/'position_trace.json') if r['phase']=='next_model_prediction'}
    base=predictions(base_path)
    actual=predictions(test_path)
    output=[]
    for step in sorted(base.keys() & actual.keys()):
        reference,edited=base[step],actual[step]
        def probs(observation):
            return {(row['position'],row['token_id']):row['probability'] for row in observation['records']}
        first,second=probs(reference),probs(edited)
        require(first.keys()==second.keys(), 'Different watched rows in matched follow-up')
        keys=[k for k in first if k[0] not in (site['left'],site['right'])]
        delta=np.array([second[k]-first[k] for k in keys])
        worst=keys[int(np.argmax(np.abs(delta)))]
        a,b=[next(z for z in o['summary'] if z['token_id']==site['token']) for o in (reference,edited)]
        shift=b['local_centroid']-a['local_centroid'] if None not in (a['local_centroid'],b['local_centroid']) else None
        output.append(dict(branch=label,completed_step=step,unedited_positions=len({p for p,_ in keys}),
            watched_tokens=len({t for _,t in keys}),unedited_rms=float(np.sqrt(np.mean(delta**2))),
            unedited_max_abs=float(np.max(np.abs(delta))),max_abs_position=worst[0],max_abs_token=worst[1],
            delta_anchor_at_left=second[site['left'],site['token']]-first[site['left'],site['token']],
            delta_anchor_at_right=second[site['right'],site['token']]-first[site['right'],site['token']],
            anchor_local_mass_delta=b['local_mass']-a['local_mass'],anchor_centroid_delta=shift,
            baseline_focus_stopped=reference['focus_stopped'],edited_focus_stopped=edited['focus_stopped']))
    return output


def compare_primary_baselines(run,case):
    gates=[run/k/case.replace(':','-')/'mbpp_gate' for k in ('primary_1','primary_2')]
    if not all((g/'gate.json').exists() and read_json(g/'gate.json')['status']=='passed' for g in gates):
        return None
    gate_records=[read_json(g/'gate.json') for g in gates]
    require(all(all(g['checks'].values()) for g in gate_records), 'Incomplete matched-batch gate')
    identities=[read_json(g/'prefill_2_full_identity.json') for g in gates]
    require(identities[0].keys()==identities[1].keys(), 'Different identity schemas')
    snapshots={k:identities[0][k]==identities[1][k] for k in identities[0]}
    states=[x['state']['leaves'] for x in identities]
    arrays=[np.load(g/'native_tokens.npy',allow_pickle=False)[:,:256] for g in gates]
    require(arrays[0].shape==arrays[1].shape==(4,256), 'Wrong original native batch')
    differences=np.count_nonzero(arrays[0]!=arrays[1],axis=1).tolist()
    focus=gate_records[0]['focus']
    require(gate_records[1]['focus']==focus, 'Different focus member')
    with np.load(gates[0]/'native_events.npz') as a, np.load(gates[1]/'native_events.npz') as b:
        require(set(a.files)==set(b.files), 'Different event schemas')
        fields,focus_fields={},{}
        for k in a.files:
            x,y=a[k],b[k]
            common=min(len(x),len(y))
            changed=np.flatnonzero(np.any((x[:common]!=y[:common]).reshape(common,-1),axis=1))
            fields[k]=dict(same_shape=x.shape==y.shape,equal=not len(changed) and x.shape==y.shape,
                           first_difference_step=int(changed[0])+1 if len(changed) else None)
            if x.ndim>=2 and x.shape[1]==4:
                upto=min(common,*(int(g['focus_stop_step'] or common) for g in gate_records))
                changed=np.flatnonzero(np.any((x[:upto,focus]!=y[:upto,focus]).reshape(upto,-1),axis=1))
                focus_fields[k]=dict(common_active_steps=upto,first_difference_step=int(changed[0])+1 if len(changed) else None)
    loading=[read_json(run/k/'loading/loading.json') for k in ('primary_1','primary_2')]
    matching={k:loading[0][k]==loading[1][k] for k in ('batch','focus','seed','rendered_prompts',
             'checkpoint_identity_file_sha256','resident_parameter_bytes','post_native_import_flags')}
    matching['device_uuid_model_driver']=[(g['uuid'],g['name'],g['driver_version']) for g in loading[0]['gpus']]==[
        (g['uuid'],g['name'],g['driver_version']) for g in loading[1]['gpus']]
    caches=[x['cache']['leaves'] for x in identities]
    require(caches[0].keys()==caches[1].keys(), 'Different cache tree')
    matching['case_and_tokenized_inputs']=read_json(gates[0].parent/'case.json')==read_json(gates[1].parent/'case.json')
    return dict(full_breakpoint_equal=all(snapshots.values()),breakpoint_components=snapshots,
        state_leaves={k:states[0][k]==states[1].get(k) for k in states[0]},
        cache_leaves=len(caches[0]),different_cache_leaves=sum(v!=caches[1][k] for k,v in caches[0].items()),
        focus_stops=[g['focus_stop_step'] for g in gate_records],batch_steps=[g['native_steps'] for g in gate_records],
        final_canvas0_token_differences_by_member=differences,all_native_events_equal=all(v['equal'] for v in fields.values()),
        event_fields=fields,focus_event_fields=focus_fields,matching_provenance=matching,
        sources=[{name:sha256(g/name) for name in ('gate.json','prefill_2_full_identity.json',
                                        'native_events.npz','native_tokens.npy')} for g in gates])


def build(study,folder):
    folder.mkdir(parents=True)
    cfg=read_json(study/'plan.json')['config']
    previous=read_json(study/'archived_analysis/archived_responses.json')
    for record in previous.values():
        require(sha256(archived_output(record['source'], study.parent)/'position_report.json')==record['report_sha256'],'Prior report changed')
        require(all(all(v.values()) for v in record['controls'].values()),'Prior saved controls failed')
    archived=read_json(study/'archived_analysis/baseline_calibration.json')
    census=read_json(study/'representation/census.json')
    projection=study/'representation/projection.json'
    data=read_json(projection) if projection.exists() else None
    eligible=[(u,arm,r) for u in census for arm,r in u['arms'].items() if r['eligible']]
    unique={(u['row_sha256'],r['token']):(u,arm,r) for u,arm,r in eligible}
    unique_rows=[]
    for i,((digest,token),(u,arm,r)) in enumerate(unique.items(),1):
        members=[f"{v['case']} step {v['step']} process {v['process']} {a}" for v,a,t in eligible
                 if v['row_sha256']==digest and t['token']==token]
        unique_rows.append(dict(figure_index=i,row_sha256=digest,anchor=token,piece=r['piece'],observations=' | '.join(members),
                                original_pass=r['representations']['original']['passes'],centered_pass=r['representations']['centered']['passes']))
    write_csv(folder/'distinct_inputs.csv',unique_rows)
    numerator={m:sum(r['representations'][m]['passes'] for u,a,r in eligible) for m in ('original','centered')}
    study_arms={}
    for arm in cfg['arms']:
        entries=[r for u,a,r in eligible if a==arm]
        study_arms[arm]=dict(eligible=len(entries),possible=len(census),original=sum(r['representations']['original']['passes']
                               for r in entries),centered=sum(r['representations']['centered']['passes'] for r in entries))
    statuses,results,centered_steps={},[],[]
    for run in sorted(study.glob('job-*')):
        if not run.is_dir():
            continue
        name=run.name
        status=read_json(run/'status.json') if (run/'status.json').exists() else {}
        load_path=run/'loading/loading.json'
        if (run/'validation_reference.json').exists():
            load_path=run/read_json(run/'validation_reference.json')['path']
        loading=read_json(load_path) if load_path.exists() else {}
        record=dict(science_stage=status.get('stage','not_started'),loading=loading.get('status','not_recorded'),
                    loading_stage=loading.get('stage'),gpus=loading.get('gpus'),failure=loading.get('error') or status.get('error'),
                    advance=status.get('advance'),conditional=status.get('conditional'),workers={})
        for path in sorted(run.glob('*/worker.json')):
            w=read_json(path)
            rec=dict(status=w['status'],gates={},cases={},error=w.get('error'))
            for c,case in w.get('cases',{}).items():
                cpath=path.parent/c.replace(':','-')
                gate=cpath/'mbpp_gate/gate.json'
                rec['gates'][c]=read_json(gate) if gate.exists() else None
                rec['cases'][c]=case
                for a,r in case.get('arms',{}).items():
                    if r['status']=='complete':
                        p=archived_output(r['result'], study.parent)
                        require(sha256(p)==r['sha256'],'Paired result changed')
                        measured=read_json(p)
                        for d,detail in measured['directions'].items():
                            write_path=p.parent/d
                            require(all(sha256(write_path/f)==h for f,h in detail['raw_file_hashes'].items()),
                                    'Raw paired evidence changed')
                        results.append(dict(job=name,worker=path.parent.name,arm=a,**measured))
            record['workers'][path.parent.name]=rec
        centered=run/'centered_confirmation/manifest.json'
        if centered.exists():
            confirm=read_json(centered)
            record['centered_confirmation']=confirm
            if confirm.get('sham'):
                sham_path=centered.parent/'sham_controls'
                require(read_json(sham_path/'evaluation.json')==confirm['sham']
                        and read_json(sham_path/'sham/branch.json')==read_json(sham_path/'repeat_sham/branch.json')
                        and read_json(sham_path/'sham/position_trace.json')==read_json(sham_path/'repeat_sham/position_trace.json'),
                        'Saved physical sham or its repeat differs from its manifest')
                rows=followup_changes(sham_path/'baseline',sham_path/'sham','physical zero dose',confirm['site'])
                require(rows and abs(rows[0]['unedited_max_abs']-confirm['sham']['max_step3_unedited_delta'])<1e-14,
                        'Raw sham difference disagrees with the native decision')
                centered_steps.extend(dict(job=name,**r) for r in rows)
            if confirm['status']=='complete':
                p=archived_output(confirm['result'], study.parent)
                require(sha256(p)==confirm['sha256'] and confirm['sham']['passed'],'Centered trial or its sham changed')
                pair=read_json(p)
                for direction,d in pair['directions'].items():
                    require(all(sha256(p.parent/direction/f)==h for f,h in d['raw_file_hashes'].items()),'Centered evidence changed')
                    rows=followup_changes(p.parent/direction/'baseline',p.parent/direction/'forward',direction,confirm['site'])
                    centered_steps.extend(dict(job=name,**r) for r in rows)
                results.append(dict(job=name,worker='independent_confirmation',arm='centered quote',**pair))
        record['cross_process_baseline']=compare_primary_baselines(run,cfg['primary_case'])
        statuses[name]=record
    trials=[]
    for measured in results:
        for direction,detail in measured['directions'].items():
            spatial=measured['spatial']
            trials.append(dict(worker=measured['worker'],case=measured['case_id'],arm=measured['arm'],direction=direction,
                anchor=measured['site']['token'],positions=str([measured['site']['left'],measured['site']['right']]),
                request=detail['request'],loss=detail['loss'],gain=detail['gain'],margin=spatial['scores'][direction]['intended_margin'],
                token_wins_both=len(spatial['bidirectional_tokens']),coherent=spatial['coherent'],odd_rms=spatial['odd_rms'],
                shared_rms=spatial['shared_rms'],native_stop=(detail['branch']['completed_step'] if detail['branch']['focus_stopped'] else None),
                baseline_stop=(detail['baseline']['completed_step'] if detail['baseline']['focus_stopped'] else None),
                sampled=detail['step3_unedited']['sampled_changed_count'],accepted=detail['step3_unedited']['accepted_changed_count'],
                canvas=detail['step3_unedited']['after_changed_count'],final_canvas_changed=detail['final_token_changes'],
                final_text_equal=detail['final_text_equal']))
    write_csv(folder/'native_directions.csv',trials)
    if data:
        write_csv(folder/'projection.csv',projection_rows(data))
    summary=dict(utc=datetime.now().astimezone().isoformat(),raw_sha256={str(p.relative_to(study)):sha256(p) for p in
        [study/'plan.json',study/'source_freeze.json',study/'representation_plan.json',study/'representation/census.json',
         study/'archived_analysis/archived_responses.json',*([projection] if data else [])]},
        archival_probes=len(previous),archival_coherent=sum(r['spatial']['coherent'] for r in previous.values()),
        archival_pooled_both=sum(r['spatial']['pooled_both'] for r in previous.values()),archived_forecasts=archived,
        possible=len(census)*2,eligible=len(eligible),unique_input_anchors=len(unique),
        distinct_prompt_step_arms=len({(u['case'],u['step'],a) for u,a,r in eligible}),passing=numerator,
        prompts=sorted({u['case'] for u,a,r in eligible}),instrument_by_arm=study_arms,
        projection=data,jobs=statuses,validated_native_pairs=len(results),native_directions=trials,
        sensitivity=read_json(study/'score_sensitivity/summary.json') if (study/'score_sensitivity/summary.json').exists() else None,
        stock_cpu_embedder=read_json(study/'representation/stock_cpu_embedder.json')
                           if (study/'representation/stock_cpu_embedder.json').exists() else None,
        historical_semantic_control=read_json(study/'semantic_specificity/summary.json')
                           if (study/'semantic_specificity/summary.json').exists() else None)
    roles_path = study/'positional_roles_aligned/summary.json'
    if roles_path.exists():
        roles = read_json(roles_path)
        require(roles['plan_sha256'] == sha256(study/'positional_roles_aligned_plan.json'), 'Changed role analysis identity')
        compared = roles['comparisons']
        summary['archived_positional_roles'] = dict(source=str(roles_path.relative_to(study)), sha256=sha256(roles_path),
            comparison_count=len(compared), aligned=sum(r['aligned'] for r in compared), terminal=roles['n_native_terminal_pairs'],
            counts=roles['counts'], first_followup_sample_changes=sum(r['role_changed_sampled']>0 for r in compared),
            first_followup_acceptance_changes=sum(r['role_changed_accepted']>0 for r in compared),
            first_followup_canvas_changes=sum(r['role_changed_after']>0 for r in compared),
            final_text_changes=sum(not r['final_text_equal'] for r in compared),
            figure='positional_roles_figure/role_response.png', trajectory='positional_roles_figure/rename_trajectory.json')
    feasibility = study/'role_feasibility_endpoints/summary.json'
    if feasibility.exists():
        inventory = read_json(feasibility)
        require(inventory['plan_sha256'] == sha256(study/'role_feasibility_plan.json'), 'Changed feasibility protocol')
        summary['role_baseline_feasibility'] = dict(source=str(feasibility.relative_to(study)), sha256=sha256(feasibility),
            cases_with_common_candidates=[case for case, rows in inventory['common'].items() if rows],
            independent_cases=[c for c in inventory['common'] if c!=cfg['primary_case']], technical_processes=len(inventory['processes']))
    if centered_steps:
        write_csv(folder/'centered_followups.csv',centered_steps)
        summary['centered_followups']=centered_steps
        fig,axes=plt.subplots(1,2,figsize=(9.5,3.8),constrained_layout=True)
        for label,color,marker in [('physical zero dose','#666666','x'),('right','#17638a','o'),('left','#a35e2d','s')]:
            lines=[r for r in centered_steps if r['branch']==label]
            if not lines:
                continue
            steps=[r['completed_step'] for r in lines]
            axes[0].plot(steps,[r['unedited_rms'] for r in lines],marker=marker,label=label,color=color)
            axes[1].plot(steps,[r['anchor_centroid_delta'] for r in lines],marker=marker,label=label,color=color)
        axes[0].set(xlabel='Completed denoising step',ylabel='RMS probability difference',title='Twelve unedited rows, four tokens')
        axes[0].set_yscale('symlog',linthresh=1e-7)
        axes[0].legend(frameon=False)
        axes[1].set(xlabel='Completed denoising step',ylabel='Centroid difference in token positions',title='Quote in the 14-row window')
        axes[1].axhline(0,ls=':',lw=.7,color='.5')
        for ax in axes:
            ax.set_xticks(sorted({r['completed_step'] for r in centered_steps}))
        fig.savefig(folder/'centered_followups.png',dpi=175)
        plt.close(fig)
    write_json(folder/'summary.json',summary)
    fig,ax=plt.subplots(1,2,figsize=(11,4.9),constrained_layout=True)
    x=np.arange(1,len(unique)+1)
    for method,color,label in [('original','#a04e35','Original BF16'),('centered','#227b79','Centered BF16')]:
        values=[r['representations'][method]['dose'] for u,a,r in unique.values()]
        worst=[max(v['max_departure']/v['target_tolerance'],v['mass_imbalance']/v['between_tolerance'],
                   v['cross_direction_gap']/v['between_tolerance']) for v in values]
        ax[0].scatter(x,worst,s=28,alpha=.88,label=label,color=color)
    ax[0].axhline(1,color='.3',ls='--',lw=1)
    ax[0].set(yscale='log',xlabel='Distinct saved row pair and anchor',ylabel='Largest dose error / allowed tolerance',
              title='Dose delivery on four archived prompts')
    ax[0].legend(frameon=False)
    if data:
        keys=['quote/right','quote/left','lexical/right','lexical/left']
        x=np.arange(4)
        for i,(method,color) in enumerate([('original','#a04e35'),('centered','#227b79')]):
            y=[data['arms'][k.split('/')[0]]['projection'][method][k.split('/')[1]]['relative_error'] for k in keys]
            ax[1].bar(x+(i-.5)*.34,y,.32,color=color,label=method.capitalize()+' BF16')
        ax[1].set(yscale='log',xticks=x,xticklabels=[k.replace('/','\n') for k in keys],
                  ylabel='Error / ideal SC displacement',title='Checkpoint embedding projection on MBPP277')
        ax[1].legend(frameon=False)
    else:
        ax[1].axis('off')
    fig.savefig(folder/'dose_fidelity.png',dpi=175)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.7,5.3),constrained_layout=True)
    labels=list(previous)
    y=np.arange(len(labels))
    for key,color,symbol,dy in [('right','#2c719b','o',-.10),('left','#b46c38','s',.10)]:
        margins=[previous[label]['spatial']['scores'][key]['intended_margin'] for label in labels]
        ax.scatter(margins,y+dy,marker=symbol,color=color,label=key.capitalize()+' edit',s=36)
    ax.axvline(0,color='.3',lw=1)
    ax.set(xscale='symlog',xlabel='Intended-direction fit margin (probability RMSE)',yticks=y,
           yticklabels=[x.replace('prior_','H100 ').replace('pilot_','Pilot ').replace('_',' ') for x in labels],
           title='Historical next prediction at untouched rows, one prompt')
    ax.set_xscale('symlog',linthresh=1e-7)
    ax.legend(frameon=False)
    fig.savefig(folder/'archived_direction_margins.png',dpi=175)
    plt.close(fig)
    if summary['historical_semantic_control']:
        with (study/'semantic_specificity/per_position.csv').open() as f:
            points=[r for r in csv.DictReader(f) if r['intervention']=='three_v' and r['comparator']=='three_original']
        fig,ax=plt.subplots(figsize=(8.4,3.7),constrained_layout=True)
        for group,label,color in [({44,48},'Two unedited key sites','#196a75'),({52,55,59},'Same-distance controls','#b46c38'),
                                  ({int(v['pos']) for v in points}-{44,48,52,55,59},'Other captured unedited sites','#8b96a0')]:
            subset=[r for r in points if int(r['pos']) in group]
            ax.scatter([int(r['pos']) for r in subset],[(float(r['delta_low'])+float(r['delta_high']))/2 for r in subset],
                       color=color,s=44,label=label)
        ax.axhline(0,color='.5',lw=.7)
        ax.set(xlabel='Canvas position',ylabel='Change in probability of k',title='Historical rename at three value sites, MBPP277')
        ax.legend(frameon=False,loc='center left')
        fig.savefig(folder/'role_matched_control.png',dpi=175)
        plt.close(fig)
    if trials:
        fig,axes=plt.subplots(1,2,figsize=(11,max(3.5,len(trials)*.45)),constrained_layout=True)
        y=np.arange(len(trials))
        labels=[f"{r['worker']}  {r['case']}  {r['arm']}  {r['direction']}" for r in trials]
        axes[0].scatter([r['loss'] for r in trials],y-.08,color='#a04e35',label='Source loss')
        axes[0].scatter([r['gain'] for r in trials],y+.08,color='#227b79',label='Destination gain')
        axes[0].set(yticks=y,yticklabels=labels,xlabel='Realized probability mass',title='Stored physical dose')
        axes[0].legend(frameon=False)
        axes[1].scatter([r['margin'] for r in trials],y,color='#2c719b')
        axes[1].set(yticks=y,yticklabels=[],xlabel='Signed intended-direction fit margin',title='Step-3 unedited neighborhood')
        axes[1].axvline(0,color='.4',lw=1)
        fig.savefig(folder/'native_pairs.png',dpi=175)
        plt.close(fig)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.study.resolve(),args.output.resolve())
