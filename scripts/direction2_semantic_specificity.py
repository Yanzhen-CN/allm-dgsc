"""Distance-matched reanalysis of the archived MBPP277 semantic positive control."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from exp_code.positional_intervention.analyze import read_json,require,sha256,write_csv,write_json
from exp_code.positional_intervention.run_batch import ROOT


def bounds(row,targets):
    ids=json.loads(row['top_token_ids'])
    probs=json.loads(row['top_probabilities'])
    require(len(ids)==len(probs)>0 and len(set(ids))==len(ids) and all(
            0<=p<=1 for p in probs) and sorted(probs,reverse=True)==probs,'Invalid archived top probabilities')
    by_id=dict(zip(ids,probs))
    low=sum(by_id.get(t,0.) for t in targets)
    upper=min(1.,low+min(probs)*sum(t not in by_id for t in targets))
    return low,upper


def run(study):
    spec=read_json(study/'semantic_control_plan.json')
    require(sha256(study/'semantic_control_plan.json')==(study/'semantic_control_plan.sha256').read_text().strip(),
            'Changed retrospective design')
    archive=ROOT/'results/interim_sc_case_study'
    hashes={line.split(maxsplit=1)[1].lstrip('*'):line.split()[0] for line in (archive/'SHA256SUMS').read_text().splitlines()}
    fields=['input_token_id','denoiser_token_id','output_token_id','accepted','renoised','changed','reopened',
            'entropy','top_token_ids','top_probabilities','top_shaped_logits']
    branch_rows,stops,used={}, {}, {}
    direct={46,50,57}
    for key,folder in spec['branches'].items():
        path=archive/'evidence'/folder
        for f in ('branch.json','steps.csv','tokens_selected_positions.csv'):
            name=str((path/f).relative_to(archive))
            require(sha256(path/f)==hashes[name],'Changed archived field: '+name)
            used[name]=hashes[name]
        branch=read_json(path/'branch.json')
        positions={e['position'] for e in branch['edits']}
        require(positions==({'baseline':set(),'single_v':{57},'three_v':direct,'three_original':direct}[key]) and
                branch['case_id']=='mbpp:277' and branch['seed']==100008 and all(e['kind']=='sc_distribution_mix'
                and e['batch']==2 and e['after_step_number']==2 and e['first_affected_step_number']==3 and e['alpha']==1
                and e['q']=={('1550' if key=='three_original' else '566'):1.} for e in branch['edits']),
                'Foreign case or different historical perturbation')
        stops[key]=dict(step=branch['actual_total_steps'],reason=branch['stop_reasons'],partial=branch['partial'])
        with (path/'tokens_selected_positions.csv').open(encoding='utf-8-sig') as stream:
            rows={}
            for row in csv.DictReader(stream):
                require(row['case_id']=='mbpp:277' and row['seed']=='100008' and row['canvas_index']=='0','Foreign trace')
                k=(int(row['step_number']),int(row['canvas_position']))
                require(k not in rows,'Duplicate archived observation')
                rows[k]=row
            branch_rows[key]=rows
    b=branch_rows['baseline']
    prefix={k:tuple(r[f] for f in fields) for k,r in b.items() if k[0]<=2}
    require(prefix and all({k:tuple(r[f] for f in fields) for k,r in rs.items() if k[0]<=2}==prefix
                           for rs in branch_rows.values()),'Semantic branches do not share the saved pre-edit prefix')
    sites=sorted(p for t,p in b if t==3 and p not in direct)
    targets=[44,48]
    controls=[p for p in sites if p not in targets and min(abs(p-d) for d in direct)==2]
    groups={'key_sites':targets,'distance_two_controls':controls,'all_other_captured':[p for p in sites if p not in targets]}
    require(len(sites)==19 and controls,'Unexpected archived spatial coverage')
    comparisons,raw=[],[]
    for edit,base in spec['comparison']:
        points={}
        for pos in sites:
            a,b=(branch_rows[k][3,pos] for k in (edit,base))
            al,ah=bounds(a,[236767,620]);bl,bh=bounds(b,[236767,620])
            row=dict(intervention=edit,comparator=base,pos=pos,edited_low=al,edited_high=ah,comparator_low=bl,
                     comparator_high=bh,delta_low=al-bh,delta_high=ah-bl,delta_sample=a['denoiser_token_id']!=b['denoiser_token_id'],
                     delta_accept=a['accepted']!=b['accepted'],delta_canvas=a['output_token_id']!=b['output_token_id'])
            raw.append(row)
            points[pos]=row
        result={}
        for name,values in groups.items():
            rows=[points[p] for p in values]
            result[name]=dict(positions=values,n=len(values),mean_delta_lower=float(np.mean([r['delta_low'] for r in rows])),
                mean_delta_upper=float(np.mean([r['delta_high'] for r in rows])),
                sample_changes=sum(r['delta_sample'] for r in rows),accept_changes=sum(r['delta_accept'] for r in rows),
                canvas_changes=sum(r['delta_canvas'] for r in rows))
        t,c=result['key_sites'],result['distance_two_controls']
        comparisons.append(dict(intervention=edit,comparator=base,groups=result,
                 specificity_interval=[t['mean_delta_lower']-c['mean_delta_upper'],t['mean_delta_upper']-c['mean_delta_lower']]))
    out=study/'semantic_specificity'
    out.mkdir()
    write_csv(out/'per_position.csv',raw)
    write_json(out/'summary.json',dict(comparisons=comparisons,stops=stops,matched_saved_prefix=True,matched_prefix_rows=len(prefix),
        compared_prefix_fields=fields,hashes=used,archive_manifest_sha256=sha256(archive/'SHA256SUMS'),
        script_sha256=sha256(Path(__file__)),scope='Retrospective selected known example. Top-list omissions are bounded. One prompt.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    run(parser.parse_args().study.resolve())
