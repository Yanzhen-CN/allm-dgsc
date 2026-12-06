"""Frozen row maps, simultaneous edits, and full-state evidence for both SC channels."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from exp_code.positional_intervention.analyze import read_json, require, sha256


def protocol():
    path = STUDY/'protocol.json'
    require(sha256(path) == (STUDY/'protocol.sha256').read_text().split()[0], 'Protocol digest changed')
    return read_json(path)


def eligibility(e, p):
    m, t, s = p['member'], p['step']-1, p['start']
    if len(e['step']) <= t:
        return dict(native_left=False, reserved_right=False, checks={'observed_step_3':False}, end=None)
    canvas = np.asarray(e['after'][t,m])
    parts = p['parts']
    donor = parts['filler']+parts['initialization']+parts['conditional']
    tail = s+len(donor)+len(parts['suffix'])
    rows = slice(s,s+len(donor))
    ends = np.flatnonzero(np.isin(canvas,p['end_tokens']))
    end = int(ends[0]) if len(ends) else None
    checks = dict(active=bool(e['active'][t,m] and not e['stop'][t,m]),width=len(canvas)==p['canvas_length'],
                  exact_source=canvas[:tail].tolist()==p['prefix']+donor+parts['suffix'],
                  all_accepted=bool(np.all(e['accepted'][t,m,rows])),
                  all_top_one=e['top_ids'][t,m,rows,0].tolist()==donor,
                  all_supported=bool(np.min(e['top_probs'][t,m,rows,0]) >= 0.50))
    left = all(checks.values())
    width = len(parts['filler'])
    room = (end is not None and tail <= end < tail+12 and end+width < len(canvas) and
            canvas[end+1:end+1+width].tolist()==[p['eos']]*width)
    return dict(native_left=left,reserved_right=bool(left and room),checks=dict(**checks,reservation=bool(room)),
                end=end,minimum_source_p=float(np.min(e['top_probs'][t,m,rows,0])))


def layout(p, name, end):
    u,a,b = (p['parts'][k] for k in ('filler','initialization','conditional'))
    s, k, n = p['start'],len(u),len(b)
    cb = s+k+len(a)
    full = np.arange(p['canvas_length'],dtype=np.int32)
    prep = full.copy()
    move = full.copy()
    if name == 'native_left':
        start, stop = s,cb+n
        move[start:stop] = np.r_[full[s+k:stop],full[s:s+k]]
        target = a+b+u
        block_target, fill_target, init_target = s+len(a),s+len(a)+n,s
    elif name == 'reserved_right':
        start, stop = cb,cb+n+k
        e = cb+n
        require(end is not None and e <= end < len(full)-k,'No space for real suffix')
        prep[e:e+k] = full[s:s+k]
        prep[e+k:end+1+k] = full[e:end+1]
        move[start:stop] = np.r_[full[e:e+k],full[cb:e]]
        target = u+b
        block_target,fill_target,init_target = cb+k,cb,s+k
    else:
        raise ValueError(name)
    require(sorted(move.tolist())==full.tolist(),'Treatment is not a bijection')
    return dict(name=name,prep=prep.tolist(),move=move.tolist(),start=start,stop=stop,
                conditional_source=cb,conditional_target=block_target,filler_target=fill_target,
                initialization_target=init_target,target=target)


CHANNELS = {'neither':(False,False),'identity_copy':(True,True),'canvas_only':(True,False),
            'sc_only':(False,True),'both':(True,True),'repeat_sc_only':(False,True),'repeat_both':(True,True)}


def write_rows(engine, member, mapping, write, canvas, sc):
    """Gather from the immutable pre-write arrays, including for overlapping spans."""
    import jax
    import jax.numpy as jnp
    source = engine.state
    dst = np.asarray(write,dtype=np.int32)
    src = np.asarray(mapping,dtype=np.int32)[dst]
    if not len(dst) or not (canvas or sc):
        return
    require(dst.ndim==1 and len(np.unique(dst))==len(dst) and min(src)>=0 and
            max(src)<source.canvas.shape[1] and min(dst)>=0 and max(dst)<source.canvas.shape[1], 'Invalid row map')
    engine._editable(member,int(dst[0]))
    fields = (['canvas'] if canvas else []) + (['sc_logits','sc_embeddings'] if sc else [])
    updates = {}
    for field in fields:
        value = getattr(source,field)
        updates[field] = value.at[member,dst].set(value[member,jnp.asarray(src)])
    jax.block_until_ready(updates)
    engine.state = replace(source,**updates)
    require(all(getattr(source,k) is getattr(engine.state,k) for k in ('rng','done')) and
            engine.state.step==source.step, 'Edit changed native step, RNG or stopping')


def signature(state):
    """Rowwise bit fingerprints cover all vocabulary entries, hidden dimensions and batch members."""
    import jax
    def rows(value):
        output=[]
        for m in range(value.shape[0]):
            member=[]
            for i in range(0,value.shape[1],8):
                part=np.asarray(value[m,i:i+8])
                member.extend(hashlib.sha256(x.tobytes()).hexdigest() for x in part)
            output.append(member)
        return dict(shape=list(value.shape),dtype=str(value.dtype),rows=output)
    return dict(step=state.step,rng=np.asarray(jax.random.key_data(state.rng)).tolist(),
                done=np.asarray(state.done).tolist(),canvas=np.asarray(state.canvas).tolist(),
                sc_embeddings=rows(state.sc_embeddings),sc_logits=rows(state.sc_logits))


def prove(source, after, m, mapping, canvas, sc):
    require(all(source[key]==after[key] for key in ('step','rng','done')), 'Schedule, RNG or stopping changed')
    for field, enabled in [('canvas',canvas),('sc_logits',sc),('sc_embeddings',sc)]:
        x,y = source[field],after[field]
        if field!='canvas':
            require(x['shape']==y['shape'] and x['dtype']==y['dtype'], 'Field layout changed: '+field)
            x,y = x['rows'],y['rows']
        require(len(x)==len(y) and len(x[m])==len(mapping), 'Foreign state geometry')
        for member,(before,actual) in enumerate(zip(x,y,strict=True)):
            expected=[before[i] for i in mapping] if enabled and member==m else before
            require(expected==actual,'Incorrect field, row, or batch member: '+field)


def expected(g, p):
    return {'region':(g['start'],g['target']), 'conditional':(g['conditional_target'],p['parts']['conditional']),
            'old_conditional':(g['conditional_source'],p['parts']['conditional']),
            'filler':(g['filler_target'],p['parts']['filler']),
            'initialization':(g['initialization_target'],p['parts']['initialization'])}


def matches(ids,g,p):
    return {name:int(np.count_nonzero(np.asarray(ids)[start:start+len(target)]==target))
            for name,(start,target) in expected(g,p).items()}


def probability_readout(state,m,g,p):
    from exp_code.positional_intervention.position_math import probabilities
    wanted=expected(g,p)
    result={name:[] for name in wanted}
    pos=sorted({s+i for s,tokens in wanted.values() for i in range(len(tokens))})
    for k in range(0,len(pos),4):
        group=pos[k:k+4]
        batch=probabilities(np.asarray(state.sc_logits[m,np.array(group)],dtype=np.float32))
        for row,probs in zip(group,batch,strict=True):
            for name,(start,ids) in wanted.items():
                if start <= row < start+len(ids):
                    result[name].append(float(probs[ids[row-start]]))
    return result
