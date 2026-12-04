"""Measure direct token lookup energy of the registered block and keyword edits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import sentencepiece as spm
import tensorstore as ts

from exp_code.positional_intervention.analyze import read_json,write_json,sha256,require,write_csv
from exp_code.positional_intervention.run_batch import ROOT
from scripts.direction2_constructs_ops import geometry,edited_canvas,ast_readout


def run(study):
    spec=read_json(study/'embedding_dose_plan.json')
    seq=read_json(study/'design.json')['sequence']
    late=read_json(study/'late_design.json')
    path=Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])
    tok=spm.SentencePieceProcessor(model_file=str(path/'tokenizer.model'))
    cases=[(f['name'],geometry(tok,f,seq),f) for f in seq['fixtures']]
    calibration=read_json(study/'archive-windows/late-eligibility.json')
    old=next(a for a in calibration if a['selected']==23)
    cases.append(('archived_mbpp464_step23',old['geometry'],dict(name=late['function'],block=late['condition'])))
    require([c[0] for c in cases]==spec['cases'],'Different registered lookup inputs')
    out=study/'embedding-dose'
    out.mkdir()
    leaf=read_json(ROOT/spec['embedding_identity'])['leaves']["['embedder']['input_embedding']"]
    store=ts.open({'driver':'zarr','kvstore':{'driver':'ocdbt','base':{'driver':'file','path':str(path)+'/'}},
                   'path':'embedder.input_embedding'},open=True).result()
    table=np.ascontiguousarray(store.read().result())
    hashed=hashlib.sha256(memoryview(table.view(np.uint8))).hexdigest()
    require(list(table.shape)==leaf['shape'] and str(table.dtype)==leaf['dtype'] and hashed==leaf['sha256'],
            'Lookup table differs from native restored BF16 bytes')
    ids=sorted({t for _,g,_ in cases for t in g['scaffold']+g['filler']})
    vectors={v:np.asarray(table[v],dtype=np.float64) for v in ids}
    del table,store
    cases_out={};flat=[]
    for name,g,fixture in cases:
        s,n,k=g['start'],g['length'],g['width']
        base=np.array(g['scaffold'])
        union=slice(s,s+n+k)
        def emb(x):return np.stack([vectors[int(i)] for i in x[union]])
        original=emb(base)
        def measure(arr):
            delta=emb(arr)-original
            return dict(changed_ids=int(np.count_nonzero(arr[union]!=base[union])),
                        norm=float(np.linalg.norm(delta)),
                        relative_to_baseline=float(np.linalg.norm(delta)/np.linalg.norm(original)),
                        per_row_norm=np.linalg.norm(delta,axis=1).tolist())
        metrics={arm:measure(edited_canvas(base,g,arm)) for arm in seq['branches']}
        whole=metrics['block_and_declaration']
        keyword=metrics['keyword_and_declaration']
        err=whole['norm']**2-(metrics['declaration_only']['norm']**2+metrics['block_only']['norm']**2)
        require(abs(err)<1e-9*max(1.,whole['norm']**2) and metrics['self_copy']['norm']==0
                and whole==metrics['repeat_combined'],'Native lookup dose controls failed')
        rng=np.random.default_rng(spec['seed'])
        donor=np.array(g['block']);content=np.array([i for i,t in enumerate(donor) if tok.decode([int(t)]).strip()])
        matched=[];seen=set()
        for draw in range(spec['shuffle_draws']):
            perm=donor.copy();perm[content]=rng.permutation(donor[content])
            signature=tuple(perm.tolist())
            if signature in seen:continue
            seen.add(signature)
            if np.mean(perm[content]!=donor[content])<spec['min_nonspace_changed_fraction']:continue
            arr=base.copy();arr[s+k:s+k+n]=perm;arr[s:s+k]=g['filler']
            if np.count_nonzero(arr[union]!=base[union])!=whole['changed_ids']:continue
            m=measure(arr);rel=abs(m['norm']/whole['norm']-1)
            if rel>spec['shuffle_relative_tolerance']:continue
            syntax=ast_readout(tok.decode(arr.tolist()),fixture,seq)
            if syntax['block']:continue
            matched.append(dict(draw=draw,relative_dose_error=rel,donor_permutation=perm.tolist(),
                                altered_content=int(np.count_nonzero(perm[content]!=donor[content])),
                                parseable_function=syntax['parsed'],**m))
        chosen=min(matched,key=lambda a:(a['relative_dose_error'],a['draw'])) if matched else None
        for arm,d in metrics.items():flat.append(dict(case=name,arm=arm,norm=d['norm'],changed_ids=d['changed_ids'],
                                                      relative_to_baseline=d['relative_to_baseline']))
        cases_out[name]=dict(source=s,target=s+k,block_tokens=n,arms=metrics,
            whole_to_keyword_norm=whole['norm']/keyword['norm'],disjoint_squares_error=err,
            shuffled_distinct=len(seen),matched_shuffles=len(matched),closest_shuffle=chosen)
    write_json(out/'result.json',dict(plan_sha256=sha256(study/'embedding_dose_plan.json'),
               table_shape=leaf['shape'],dtype=leaf['dtype'],verified_table_sha256=hashed,
               restored_identity_sha256=sha256(ROOT/spec['embedding_identity']),cases=cases_out))
    write_csv(out/'arms.csv',flat)
    print('WHOLE_TO_KEYWORD',[(k,round(v['whole_to_keyword_norm'],5),v['matched_shuffles']) for k,v in cases_out.items()])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    run(cli.parse_args().study.resolve())
