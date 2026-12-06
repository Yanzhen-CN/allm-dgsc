"""Offline test of BF16 dose fidelity on saved full-vocabulary model predictions."""

import argparse
import hashlib
from pathlib import Path

import ml_dtypes
import numpy as np

from .analyze import read_json, require, sha256, write_csv, write_json
from .position_math import probabilities, relocate_rows
from .run_batch import ROOT
from .viability_math import dose_metrics


def stored_probs(rows, center):
    if center:
        rows=rows-rows.max(axis=1,keepdims=True)
    return probabilities(rows.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float32))


def compare(rows,token,policy, vectors=None):
    """The original stored rows are the comparator for both representations."""
    original=probabilities(rows)
    capacities=[relocate_rows(x,token,1.)[1]['requested_delta'] for x in (rows,rows[::-1])]
    nominal=min(policy['ceiling'],policy['capacity_fraction']*min(capacities))
    require(nominal>0,'Nonpositive bilateral dose')
    requested={}
    for direction,x,cap in zip(('right','left'),(rows,rows[::-1]),capacities):
        edited,detail=relocate_rows(x,token,nominal/cap)
        require(abs(detail['requested_delta']-nominal)<1e-12,'Changed nominal request')
        requested[direction]=edited if direction=='right' else edited[::-1]
    if vectors is not None:
        vectors['baseline']=original
        for k,edited in requested.items():
            vectors['ideal_'+k]=probabilities(edited)
    results={}
    for name,center in [('original',False),('centered',True)]:
        zero=stored_probs(rows,center)
        tv=(.5*np.abs(zero-original).sum(axis=1)).tolist()
        if vectors is not None:
            vectors[name+'_zero']=zero
        measured={}
        for direction,edited in requested.items():
            after=stored_probs(edited,center)
            src,dst=(0,1) if direction=='right' else (1,0)
            delta=after[:,token]-original[:,token]
            measured[direction]=dict(loss=float(-delta[src]),gain=float(delta[dst]),
                target_tv=(.5*np.abs(after-probabilities(edited)).sum(axis=1)).tolist())
            if vectors is not None:
                vectors[name+'_'+direction]=after
        dose=dose_metrics(list(measured.values()),nominal,policy)
        results[name]=dict(dose=dose,zero_tv=tv,passes=dose['eligible'] and max(tv)<=.001,
                           zero_anchor_delta=(zero[:,token]-original[:,token]).tolist(),**measured)
    return dict(nominal=nominal,capacities=capacities,representations=results)


def candidates(rows,tokenizer):
    p=probabilities(rows)
    support=np.minimum(*p)
    tokens=[(-float(support[t]),int(t)) for t in np.flatnonzero(support>=.025)
            if (w:=tokenizer.decode([int(t)]).strip()).isascii() and w.isidentifier() and len(w)>=2]
    return {'quote':12234 if support[12234]>=.01 else None,'lexical':min(tokens)[1] if tokens else None}


def census(study,plan,tokenizer,config):
    old=ROOT/plan['archive']
    out=study/'representation'
    units, cache, flat=[],{},[]
    for n in range(1,4):
        path=old/('process_'+str(n))
        worker=read_json(path/'worker.json')
        require(all(worker[k]=='passed' for k in ('status','native_gate','mbpp_gate','early_controls','controls')),
                'Archived native or instrumentation control failed')
        case=read_json(path/'case.json')
        stopped=np.zeros(4,dtype=bool)
        for step in (1,2):
            folder=path/'early/instrumented'/('step_'+str(step))
            files=[folder/f for f in ('acceptance.npz','prediction_rows.npz')]+[path/'case.json']
            require(all(sha256(f)==worker['artifacts'][str(f.relative_to(path))] for f in files),
                    'Archival case, logits or acceptance checksum mismatch')
            with np.load(files[0]) as acc,np.load(files[1]) as data:
                require(data['positions'].tolist()==[20,42,43] and data['logits'].shape[:2]==(4,3),'Wrong archived slices')
                stopped|=np.asarray(acc['stop'],bool)
                logits=data['logits'][:,1:3]
                for b,c in enumerate(case['batch']):
                    rows=logits[b]
                    key=hashlib.sha256(rows.tobytes()).hexdigest()
                    chosen=candidates(rows,tokenizer)
                    unit=dict(process=n,case=c['id'],focus=b,step=step,seed=case['seed'],row_sha256=key,active=not bool(stopped[b]),
                              capture_sha256=worker['artifacts'][str(files[1].relative_to(path))],arms={})
                    for name,t in chosen.items():
                        detail=dict(token=t)
                        if t is None or stopped[b]:
                            detail.update(eligible=False,reason='insufficient shared support' if t is None else 'stopped')
                        else:
                            if (key,t) not in cache:
                                cache[key,t]=compare(rows,t,config['dose'])
                            detail.update(eligible=True,piece=tokenizer.decode([t]),**cache[key,t])
                        unit['arms'][name]=detail
                        flat.append(dict(process=n,case=c['id'],step=step,arm=name,active=unit['active'],eligible=detail['eligible'],
                            token=t,piece=detail.get('piece'),row_sha256=key,nominal=detail.get('nominal'),
                            **{method:(detail['representations'][method]['passes'] if detail['eligible'] else None)
                               for method in ('original','centered')}))
                    units.append(unit)
    write_json(out/'census.json',units)
    write_csv(out/'census.csv',flat)
    return flat


def project(study,config,checkpoint):
    import tensorstore as ts
    previous=ROOT/config['previous_study']/'job-14229213'
    block=read_json(previous/'status.json')['primary']['process_1']
    watched=next((previous/'process_1/attempts').glob('*/mbpp_gate/prefill_2_watched_rows.npz'))
    require(sha256(watched)==block['gate_hashes'][str(watched.relative_to(previous/'process_1'))],'Projection breakpoint changed')
    choices=read_json(study/'archived_analysis/baseline_calibration.json')['process_1']['predicted']
    all_vectors,sites={},{}
    with np.load(watched) as archive:
        logits=archive['sc_logits']
        for arm,details in choices.items():
            site=details['site']
            offset=site['left']-config['lexical']['search_rows'][0]
            vectors={}
            sites[arm]=dict(site=site,outcome=compare(logits[offset:offset+2],site['token'],config['dose'],vectors))
            all_vectors.update({arm+'/'+k:v for k,v in vectors.items()})
    keys=list(all_vectors)
    # Match the model's BF16 probability cast. Accumulate the actual checkpoint table on CPU in bounded blocks.
    weights=np.concatenate([all_vectors[k] for k in keys]).astype(ml_dtypes.bfloat16)
    del all_vectors
    table=ts.open({'driver':'zarr','kvstore':{'driver':'ocdbt','base':{'driver':'file','path':str(checkpoint)+'/'}},
                   'path':'embedder.input_embedding'},open=True).result()
    require(tuple(table.shape)==(262144,2816) and table.dtype.name=='bfloat16','Foreign embedding table')
    result=np.zeros((len(weights),table.shape[1]),np.float32)
    digest=hashlib.sha256()
    for i in range(0,table.shape[0],1024):
        shard=np.ascontiguousarray(table[i:i+1024].read().result())
        digest.update(shard.view(np.uint8))
        result+=weights[:,i:i+len(shard)].astype(np.float32)@shard.astype(np.float32)
    restored=ROOT/'outputs/direction2-first-step-20261201-221330/job-14224524/process_1/weights'
    trees=list(restored.glob('*.json'))
    ref=next(v for p in trees for k,v in read_json(p).get('leaves',{}).items() if k=="['embedder']['input_embedding']")
    require(digest.hexdigest()==ref['sha256'],'Actual input embedding bytes differ from the restored native checkpoint')
    # Common sqrt(embed_dim) cancels from all relative norms and cosines.
    by_key=dict(zip(keys,np.split(result,len(keys)),strict=True))
    norm=np.linalg.norm
    for arm,details in sites.items():
        read=lambda name:by_key[arm+'/'+name].astype(np.float64)
        baseline=read('baseline')
        projection={}
        for method in ('original','centered'):
            zero=norm(read(method+'_zero')-baseline)
            vals={}
            for direction in ('right','left'):
                expected=read('ideal_'+direction)-baseline
                observed=read(method+'_'+direction)-baseline
                vals[direction]=dict(relative_error=float(norm(expected-observed)/norm(expected)),
                    cosine=float(np.vdot(expected,observed)/(norm(expected)*norm(observed))) if norm(observed) else None,
                    ideal_delta_relative_to_base=float(norm(expected)/norm(baseline)),
                    zero_relative_to_ideal_delta=float(zero/norm(expected)))
            projection[method]=dict(zero_relative_to_baseline=float(zero/norm(baseline)),**vals)
        details['projection']=projection
    write_json(study/'representation/projection.json',dict(arms=sites,embedding_sha256=digest.hexdigest(),
        checkpoint=str(checkpoint),shape=list(table.shape),native_restored_hash_reference=str(restored),
        arithmetic='BF16 probability operands and BF16 checkpoint, CPU float32 blocked product and accumulation.'))


def main():
    from gemma import gm
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    args=parser.parse_args()
    study=args.study.resolve()
    config=read_json(study/'plan.json')['config']
    require(sha256(study/'representation_plan.json')==(study/'representation_plan.sha256').read_text().strip(),
            'Offline representation plan changed')
    plan=read_json(study/'representation_plan.json')
    checkpoint=Path(read_json(ROOT/read_json(ROOT/config['pilot'])['run_config'])['checkpoint'])
    out=study/'representation'
    out.mkdir()
    tokenizer=gm.text.Gemma4Tokenizer(path=str(checkpoint/'tokenizer.model'))
    flat=census(study,plan,tokenizer,config)
    print('CENSUS_ROWS',len(flat),flush=True)
    project(study,config,checkpoint)
    print('CHECKPOINT_PROJECTION_COMPLETE',flush=True)


if __name__=='__main__':
    main()
