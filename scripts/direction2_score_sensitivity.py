"""Calibrate the spatial score on known translations of saved native baselines."""

import argparse
from pathlib import Path

import numpy as np

from scripts.direction2_archive_paths import archived_output
from exp_code.positional_intervention.analyze import read_json,require,sha256,write_csv,write_json
from exp_code.positional_intervention.paired_quote import translation_scores
from exp_code.positional_intervention.viability_analysis import prediction


def maps(folder,step):
    return {name:{(r['position'],r['token_id']):r['probability'] for r in
            prediction(read_json(folder/name/'position_trace.json'),step)['records']}
            for name in ('baseline','forward','reverse')}


def matrix(rows,positions,tokens,shift):
    return np.array([[rows[pos-shift,t] for pos in positions] for t in tokens])


def success(observed,templates,tokens,tolerance):
    counts=np.zeros(len(tokens),int)
    scores=[]
    for d in (-1,1):
        arr=observed[d]
        scores.append(translation_scores(arr,templates,d,tolerance))
        for i in range(len(tokens)):
            tiny={k:v[i:i+1] for k,v in templates.items()}
            counts[i]+=translation_scores(arr[i:i+1],tiny,d,tolerance)['intended_wins']
    both=all(s['intended_wins'] for s in scores)
    return dict(coherent=bool(both and (counts==2).sum()>=2),pooled_both=both,tokens_both=int((counts==2).sum()),
                margin_left=scores[0]['intended_margin'],margin_right=scores[1]['intended_margin'])


def run(study):
    spec=read_json(study/'score_sensitivity_plan.json')
    require(sha256(study/'score_sensitivity_plan.json')==(study/'score_sensitivity_plan.sha256').read_text().strip(),
            'Sensitivity design changed')
    cfg=read_json(study/'plan.json')['config']
    old=read_json(study/'archived_analysis/archived_responses.json')
    bases={}
    observed=[]
    for name,rec in old.items():
        path=archived_output(rec['source'])
        require(sha256(path/'position_report.json')==rec['report_sha256'],'Saved probe identity changed')
        p=read_json(path/'position_report.json')
        rows=maps(path,p['base_completed_step']+1)
        x=[p['source_position']+k for k in cfg['score']['center_offsets']]
        tokens=[t for t in p['watched_tokens'] if t!=p['anchor_token_id']]
        templates={k:matrix(rows['baseline'],x,tokens,k) for k in (-1,0,1)}
        if name.startswith('prior_process_'):
            require(tokens==cfg['quote']['neighbors'],'Unexpected fixed H100 token family')
            bases[name]=templates
        def center(m):
            return m-m.mean(axis=1,keepdims=True)
        gradient=center((templates[1]-templates[-1])/2)
        odd=center((matrix(rows['forward'],x,tokens,0)-matrix(rows['reverse'],x,tokens,0))/2)
        dot=float(np.vdot(gradient,odd))
        energy=float(np.vdot(gradient,gradient))
        length=float(np.vdot(odd,odd))
        observed.append(dict(probe=name,odd_to_ideal_shift_slope=dot/energy if energy else None,
                             odd_energy_aligned_with_gradient=dot**2/(energy*length) if energy and length else None,
                             shared_rms=rec['spatial']['shared_rms'],odd_rms=rec['spatial']['odd_rms']))
    grid=[]
    for a,reference in bases.items():
        for b,other in bases.items():
            for fraction in spec['grid']:
                synthetic={d:(1-fraction)*other[0]+fraction*other[d] for d in (-1,1)}
                grid.append(dict(reference=a,profile=b,same_process=a==b,fraction=fraction,
                                 **success(synthetic,reference,cfg['quote']['neighbors'],cfg['score']['tie_tolerance'])))
    path=study/'score_sensitivity'
    path.mkdir()
    write_csv(path/'dose_grid.csv',grid)
    write_csv(path/'real_odd_projection.csv',observed)
    stats=[]
    for f in spec['grid']:
        subset=[r for r in grid if r['fraction']==f and not r['same_process']]
        stats.append(dict(fraction=f,comparisons=len(subset),detected=sum(v['coherent'] for v in subset),
                          pooled=sum(v['pooled_both'] for v in subset)))
    require(len(grid)==81 and len(observed)==9,'Incomplete archived evidence or synthetic controls')
    write_json(path/'summary.json',dict(ordered_comparisons=stats,real=observed,source_sha256=sha256(Path(__file__)),
               zero_detected=stats[0]['detected'],first_all=next((r['fraction'] for r in stats if r['detected']==6),None),
               self_control={str(f):sum(r['coherent'] for r in grid if r['same_process'] and r['fraction']==f) for f in spec['grid']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    run(parser.parse_args().study.resolve())
