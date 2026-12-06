"""Observe original prefill and native steps without changing their arithmetic.

GPU arrays are hashed through bounded slices. Entropy ordering is reconstructed
on CPU from saved native entropies; CPU cumulative sums are not the native GPU
accumulation. Full native accept/sample/renoise decisions are retained separately.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .analyze import write_json, write_csv, sha256
from .analyze_reproducibility import compare_event_files
from .batch_gates import save_events
from .resident_position import _event_digest


def array_hash(value, chunk_bytes=8*1024*1024):
    if chunk_bytes < 1:
        raise ValueError('Positive transfer bound required')
    # Hash temporary slices, not np.asarray(original_weight), which can retain
    # an entire host copy in a JAX array's transfer cache.
    if not hasattr(value,'reshape'):value=np.asarray(value)
    flat=value.reshape(-1)
    count=max(1,chunk_bytes//value.dtype.itemsize)
    digest=hashlib.sha256()
    for start in range(0,value.size,count):
        part=flat[start:start+count]
        host=np.asarray(part)
        digest.update(memoryview(host.view(np.uint8)))
        del host,part
    return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=digest.hexdigest())


def tree_hash(tree, chunk_bytes=8*1024*1024, progress=None):
    leaves,structure=jax.tree.flatten_with_path(tree)
    result=dict(structure=str(structure),leaves={})
    for index,(path,value) in enumerate(leaves):
        key=jax.tree_util.keystr(path)
        result['leaves'][key]=array_hash(value,chunk_bytes)
        if progress is not None:
            progress(index+1,len(leaves),key)
    return result


def full_identity(engine,initial,chunk_bytes=8*1024*1024):
    """Same schema and full-byte identity as the existing breakpoint verifier."""
    state=engine.state
    jax.block_until_ready((state.canvas,state.sc_embeddings,state.sc_logits,state.done,engine.cache))
    jax.effects_barrier()
    identify=lambda value:tree_hash(value,chunk_bytes)
    return dict(step=state.step,state=identify(dict(canvas=state.canvas,
        sc_embeddings=state.sc_embeddings,sc_logits=state.sc_logits,
        done=state.done,rng=jax.random.key_data(state.rng))),
        cache=identify(engine.cache),full_attention_mask=identify(engine.full_attention_mask),
        positions=identify(engine.positions),attention=identify(engine.attention),sliding=identify(engine.sliding),
        initial_rng=array_hash(jax.random.key_data(initial.rng),chunk_bytes),
        initial_done=array_hash(initial.done,chunk_bytes),trace=identify(engine.recorder.events),
        recorder=identify(dict(finished=engine.recorder.finished,done=engine.recorder.done,
            final_canvas=engine.recorder.final_canvas,canvas_index=engine.recorder.canvas_index,
            previous_step=engine.recorder.previous_step)),edits=engine.edits)


def acceptance_arrays(event,entropy_bound):
    entropy=np.asarray(event['entropy'])
    order=np.argsort(entropy,axis=-1,kind='stable')
    ranks=np.argsort(order,axis=-1,kind='stable')
    sorted_entropy=np.take_along_axis(entropy,order,axis=-1)
    prefix=np.cumsum(sorted_entropy.astype(np.float64),axis=-1)-sorted_entropy.astype(np.float64)
    return dict(entropy=entropy,stable_entropy_order=order,entropy_rank=ranks,
        host_float64_prefix_before=np.take_along_axis(prefix,ranks,axis=-1),
        entropy_bound=np.asarray(entropy_bound),
        **{key:np.asarray(event[key]) for key in ('before','sampled','accepted','after','active','stop','current','target')})


def capture_step(engine,initial,folder,positions,chunk_bytes=8*1024*1024):
    folder.mkdir(parents=True,exist_ok=False)
    identity=full_identity(engine,initial,chunk_bytes)
    write_json(folder/'identity.json',identity)
    state=engine.state
    info=dict(completed_step=state.step,positions=list(positions),logits_available=state.sc_logits is not None,
        logits_scope='Native sampler prediction logits after its original temperature/filter processing; no extra forward pass.',
        ordering_scope='Stable CPU ordering of saved native entropy; host float64 prefixes are diagnostic, not native GPU sums.')
    if state.sc_logits is not None:
        # A fixed, small set of rows; full tensor content is represented by hashes.
        if state.sc_logits.shape[0]*len(positions)*state.sc_logits.shape[-1]*4>64*1024*1024:
            raise ValueError('Captured rows exceed the 64 MiB disk/host bound')
        rows=np.asarray(state.sc_logits[:,np.asarray(positions),:],dtype=np.float32)
        np.savez_compressed(folder/'prediction_rows.npz',positions=np.asarray(positions),logits=rows)
        del rows
        event=engine.recorder.events[-1]
        data=acceptance_arrays(event,engine.sampler.sample_from_predictions.entropy_bound)
        np.savez_compressed(folder/'acceptance.npz',**data)
        records=[]
        for batch in range(data['entropy'].shape[0]):
            for pos in range(data['entropy'].shape[1]):
                records.append(dict(batch=batch,position=pos,completed_step=state.step,
                    entropy=float(data['entropy'][batch,pos]),stable_rank=int(data['entropy_rank'][batch,pos]),
                    host_float64_prefix_before=float(data['host_float64_prefix_before'][batch,pos]),
                    entropy_bound=float(data['entropy_bound']),active=bool(data['active'][batch]),
                    sampled=int(data['sampled'][batch,pos]),accepted=bool(data['accepted'][batch,pos]),
                    canvas_before=int(data['before'][batch,pos]),canvas_after=int(data['after'][batch,pos])))
        write_csv(folder/'acceptance.csv',records)
    write_json(folder/'capture.json',info)
    return identity


def run_early_controls(engine,initial,*,output,positions,focus,native_events,
                       expected_step2=None,guard=lambda *args:None,memory=None,chunk_bytes=8*1024*1024):
    """Restore step 0 for baseline/instrumented/repeat; use unchanged engine.step."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if engine.state.step!=0 or engine.recorder.events or engine.edits:
        raise ValueError('Early diagnostic requires an unchanged fresh prefill')
    if not positions or len(set(positions))!=len(positions) or any(p<0 or p>=engine.sampler.canvas_length for p in positions):
        raise ValueError('Invalid fixed capture positions')
    base=engine.state;cache=engine.cache;trace=_event_digest(engine.recorder.events)
    label='__early_'+str(time.time_ns());old_limit=engine.max_snapshots
    engine.max_snapshots=max(old_limit,len(engine.snapshots)+1);engine.save(label);engine.max_snapshots=old_limit
    measure=memory or (lambda *args,**kwargs:None)
    report=dict(status='running',branches={},checks={},capture_steps=[0,1,2],nonzero_interventions=0)
    write_json(output/'controls.json',report)
    reference=None
    try:
        for name in ('baseline','instrumented','repeat_baseline'):
            guard('early '+name,120)
            engine.restore(label);folder=output/name;folder.mkdir()
            measure('early_'+name+'_restored',engine)
            if name=='instrumented':capture_step(engine,initial,folder/'step_0',positions,chunk_bytes)
            while engine.state.step<2 and not engine.finished:
                guard('early native step '+str(engine.state.step+1),60)
                engine.step()
                if name=='instrumented':capture_step(engine,initial,folder/f'step_{engine.state.step}',positions,chunk_bytes)
            final=full_identity(engine,initial,chunk_bytes)
            write_json(folder/'final_identity.json',final)
            save_events(folder/'events.npz',engine.recorder.events)
            completed=engine.state.step
            branch=dict(completed_step=completed,focus_stopped=bool(engine.state.done[focus]),
                stop_reason='step_cap' if completed>=engine.sampler.max_denoising_steps else
                    'adaptive_all' if bool(np.all(engine.state.done)) else 'diagnostic_horizon',
                requested_completed_step=2,actual_event_count=len(engine.recorder.events))
            if reference is None:
                comparison=compare_event_files(native_events,folder/'events.npz',require_full=True)
                report['checks']['early_baseline_matches_native']=comparison['equal'] and not comparison['only_second_steps']
                if expected_step2 is not None:
                    report['checks']['step2_matches_original_mbpp_gate']=final==expected_step2
                reference=final
            else:
                comparison=compare_event_files(output/'baseline/events.npz',folder/'events.npz',require_full=True)
                report['checks'][name+'_equals_baseline']=comparison['equal'] and not comparison['only_first_steps'] and not comparison['only_second_steps'] and final==reference
            write_json(folder/'comparison.json',comparison);write_json(folder/'branch.json',branch)
            report['branches'][name]=branch
            write_json(output/'controls.json',report);measure('early_'+name+'_saved',engine)
            print('EARLY_BRANCH_SAVED',name,json.dumps(branch),flush=True)
            if not all(report['checks'].values()):raise AssertionError('Early observation neutrality/native parity failed')
        report['status']='passed'
    except BaseException as error:
        report.update(status='failed',error=repr(error));raise
    finally:
        try:
            jax.effects_barrier();engine.restore(label)
            report.update(restored_state=engine.state is base,restored_cache=engine.cache is cache,
                restored_trace=_event_digest(engine.recorder.events)==trace)
            if not all(report[k] for k in ('restored_state','restored_cache','restored_trace')):
                raise AssertionError('Early restore failed')
            del engine.snapshots[label]
        except BaseException as error:
            report.update(status='failed',restoration_error=repr(error));raise
        finally:write_json(output/'controls.json',report)
    return report


def capture_compilation(engine,output):
    """Inspect after observations. Text hashes are not executable byte identity."""
    from gemma.diffusion import _sampler
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    info=dict(status='unavailable',scope='Post-collection inspection of unchanged native JIT signature; no sampling or new sampler.',
        caveat='IR/text hashes may include generated names; they do not establish executed binary equality or an autotuning cause.',
        settings={k:v for k,v in jax.config.values.items() if any(s in k for s in ('compil','cache','matmul','prng','x64','shardy'))})
    try:
        jax.effects_barrier();s=engine.state
        carry=_sampler._WhileLoopCarry(step=jnp.int32(s.step),canvas=s.canvas,sc_embeddings=s.sc_embeddings,rng=s.rng,done=s.done)
        info['jit_cached_signatures_before']=engine._advance_native._cache_size()
        lowered=engine._advance_native.lower(engine.params,engine.cache,engine.full_attention_mask,carry,jnp.int32(s.step+1))
        for name,get_text in (('stablehlo',lowered.as_text),('optimized_hlo',lambda:lowered.compile().as_text())):
            text=get_text()
            payload=text.encode()
            with gzip.open(output/(name+'.txt.gz'),'wb') as file:file.write(payload)
            info[name]=dict(uncompressed_sha256=hashlib.sha256(payload).hexdigest(),uncompressed_bytes=len(payload),
                gzip_sha256=sha256(output/(name+'.txt.gz')))
            del payload,text
        info['jit_cached_signatures_after']=engine._advance_native._cache_size()
        info['status']='captured'
    except Exception as error:info['error']=repr(error)
    write_json(output/'compilation.json',info)
    return info
