"""Measure BF16 output rounding in the checkpoint's stock encode_logits layer on CPU."""

import argparse
from pathlib import Path
import hashlib

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import tensorstore as ts

from gemma.gm.nn.gemma4._modules import Embedder
from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from exp_code.positional_intervention.position_math import probabilities,relocate_rows
from exp_code.positional_intervention.run_batch import ROOT


def run(study):
    path=study/'representation/stock_cpu_embedder.json'
    require(not path.exists() and jax.default_backend()=='cpu','Expected fresh CPU-only layer evaluation')
    spec=read_json(study/'stock_embedder_plan.json')
    require(sha256(study/'stock_embedder_plan.json')==(study/'stock_embedder_plan.sha256').read_text().strip() and
            sha256(Path(__file__))==spec['source_sha256'],'Layer audit identity changed')
    reference=read_json(study/'representation/projection.json')
    previous=ROOT/read_json(study/'plan.json')['config']['previous_study']/'job-14229213'
    p=next((previous/'process_1/attempts').glob('*/mbpp_gate/prefill_2_watched_rows.npz'))
    require(sha256(p)==read_json(previous/'status.json')['primary']['process_1']['gate_hashes'][str(p.relative_to(previous/'process_1'))],
            'Breakpoint rows changed')
    with np.load(p) as saved:
        window=saved['sc_logits']
    keys,logits,target=[],[],[]
    for arm,rec in reference['arms'].items():
        site=rec['site']
        rows=window[site['left']-36:site['right']-35]
        caps=rec['outcome']['capacities']
        nominal=rec['outcome']['nominal']
        for name,request in [('baseline',rows),('right',relocate_rows(rows,site['token'],nominal/caps[0])[0]),
                             ('left',relocate_rows(rows[::-1],site['token'],nominal/caps[1])[0][::-1])]:
            for method in ('original','centered'):
                x=request if method=='original' else request-request.max(axis=-1,keepdims=True)
                keys.append((arm,name,method))
                logits.append(x.astype(np.float32).astype(ml_dtypes.bfloat16))
                target.append(probabilities(request).astype(ml_dtypes.bfloat16))
    store=ts.open({'driver':'zarr','kvstore':{'driver':'ocdbt','base':{'driver':'file','path':reference['checkpoint']+'/'}},
                   'path':'embedder.input_embedding'},open=True).result()
    host=np.asarray(store.read().result())
    identity=hashlib.sha256(host.view(np.uint8)).hexdigest()
    require(identity==reference['embedding_sha256'] and str(host.dtype)=='bfloat16','Wrong checkpoint embedding')
    table=jax.device_put(host)
    del host
    layer=Embedder(vocab_size=table.shape[0],embed_dim=table.shape[1])
    def stock(table,values):
        return layer.apply({'params':{'input_embedding':table}},values,method=layer.encode_logits)
    def tail(table,probs):
        return jnp.einsum('...v,ve->...e',probs,table)*jnp.sqrt(table.shape[1]).astype(probs.dtype)
    x=jnp.asarray(np.stack(logits))
    ref=jnp.asarray(np.stack(target))
    actual=jax.jit(stock)(table,x)
    ideal=jax.jit(tail)(table,ref)
    replay=jax.jit(lambda table,x:tail(table,jax.nn.softmax(x.astype(jnp.float32),axis=-1).astype(x.dtype)))(table,x)
    require(actual.dtype==ideal.dtype==jnp.bfloat16 and np.array_equal(np.asarray(actual),np.asarray(replay)),
            'Exact stock encoding or the BF16 contraction control failed')
    a=dict(zip(keys,np.asarray(actual,dtype=np.float64),strict=True))
    b=dict(zip(keys,np.asarray(ideal,dtype=np.float64),strict=True))
    output={}
    for arm in reference['arms']:
        base=a[arm,'baseline','original']
        ideal_base=b[arm,'baseline','original']
        output[arm]=dict(stock_vs_high_precision_softmax_baseline_unequal=int(np.count_nonzero(base!=ideal_base)),methods={})
        for method in ('original','centered'):
            sham=a[arm,'baseline',method]-base
            sample=dict(sham_unequal_elements=int(np.count_nonzero(sham)),total_elements=base.size,
                        sham_relative_l2=float(np.linalg.norm(sham)/np.linalg.norm(base)))
            for d in ('right','left'):
                expected=b[arm,d,method]-ideal_base
                observed=a[arm,d,method]-base
                sample[d]=dict(relative_error=float(np.linalg.norm(expected-observed)/np.linalg.norm(expected)),
                               cosine=float(np.vdot(observed,expected)/(np.linalg.norm(observed)*np.linalg.norm(expected))))
            output[arm]['methods'][method]=sample
    write_json(path,dict(stock_exact_replay=True,backend=jax.default_backend(),devices=list(map(str,jax.devices())),dtype=str(actual.dtype),
                         shape=list(table.shape),table_sha256=identity,stock_source_sha256=sha256(ROOT/'dg/gemma/gm/nn/gemma4/_modules.py'),
                         input_rows_sha256=sha256(p),arms=output))
    print('STOCK_CPU_EMBEDDER_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    run(parser.parse_args().study.resolve())
