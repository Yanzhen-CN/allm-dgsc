"""Token-exact statement movement, identifier doses, and structural readouts."""
import ast
import textwrap
import numpy as np
import ml_dtypes

from exp_code.positional_intervention.analyze import require
from exp_code.positional_intervention.position_math import probabilities
from scripts.direction2_role_feasibility import first_function, examine, signature, bindings, surface_index


def geometry(tokenizer, fixture, spec):
    parts = [fixture['prefix'], fixture['block'], spec['placeholder'], fixture['suffix']]
    encoded = [tokenizer.encode(part) for part in parts]
    whole = sum(encoded, [])
    require(whole == tokenizer.encode(''.join(parts)) and tokenizer.decode(whole)==''.join(parts),
            'Nonaligned tokenization across scaffold boundaries')
    prefix, block, padding, suffix = encoded
    filler = tokenizer.encode(spec['declaration'])
    require(len(padding)==len(filler)==6 and len(block)>len(filler) and len(whole)<=256, 'Unexpected shift width')
    donor = [i for i,t in enumerate(block) if tokenizer.id_to_piece(t)=='if']
    require(len(donor)==1 and tokenizer.decode(block)==fixture['block'] and
            tokenizer.decode(filler)==spec['declaration'], 'Tokenized block or declaration incomplete')
    func,_=first_function(''.join(parts))
    require(func is not None and sum(isinstance(node,ast.If) for node in ast.walk(func))==1,
            'Fixture missing complete conditional')
    return dict(name=fixture['name'], start=len(prefix), width=len(filler), length=len(block), keyword_index=donor[0],
                scaffold=whole, block=block, filler=filler, placeholder=padding, prefix=prefix, suffix=suffix)


def edited_canvas(canvas, geo, arm):
    """Read the entire donor before any writes. Indices are relative to canvas0."""
    base=np.asarray(canvas)
    s,n,k=geo['start'],geo['length'],geo['width']
    block=base[s:s+n].copy()
    require(np.array_equal(block,geo['block']) and np.array_equal(base[s+n:s+n+k],geo['placeholder']),
            'Missing exact donor or reservation')
    result=base.copy()
    if arm=='self_copy':
        result[s:s+n+k]=base[s:s+n+k]
    elif arm in ('block_only','block_and_declaration','repeat_combined'):
        result[s+k:s+k+n]=block
    elif arm=='keyword_and_declaration':
        i=geo['keyword_index']
        result[s+k+i]=block[i]
    elif arm not in ('scaffold','declaration_only'):
        raise ValueError('Unknown statement condition '+arm)
    if arm in ('block_and_declaration','repeat_combined','keyword_and_declaration','declaration_only'):
        result[s:s+k]=geo['filler']
    return result


def names_in_scope(tokenizer, name):
    ids=[]
    for piece in (name,'▁'+name):
        token=tokenizer.piece_to_id(piece)
        if token>=0 and tokenizer.id_to_piece(token)==piece:
            ids.append(token)
    require(bool(ids), 'No single-token variant for '+name)
    return ids


def centered_rows(row, original, alternate, policy):
    raw=np.asarray(row,dtype=np.float64)
    p=probabilities(raw)
    a=float(p[original].sum())
    b=float(p[alternate].sum())
    require(not set(original)&set(alternate) and min(a,b)>0, 'Invalid token families')
    nominal=min(policy['ceiling'],policy['capacity_fraction']*min(a,b))
    rows={}
    measured={}
    for arm, delta in [('sham',0.),('toward_alternative',nominal),('toward_original',-nominal)]:
        before=raw.copy()
        before[original]+=np.log1p(-delta/a)
        before[alternate]+=np.log1p(delta/b)
        centered=(before-before.max()).astype(np.float32).astype(ml_dtypes.bfloat16)
        after=probabilities(centered.astype(np.float32))
        sign=1 if delta>=0 else -1
        loss=float((a-after[original].sum())*sign)
        gain=float((after[alternate].sum()-b)*sign)
        # Report loss at the actual donor and gain at its receiver for both directions.
        if delta<0:
            loss,gain=gain,loss
        measured[arm]=dict(request=abs(delta),loss=loss,gain=gain,loss_error=loss-abs(delta),
                           gain_error=gain-abs(delta),tv=float(.5*np.abs(after-p).sum()),
                           original_after=float(after[original].sum()),alternative_after=float(after[alternate].sum()))
        rows[arm]=centered
    vals=[measured[n][key] for n in ('toward_alternative','toward_original') for key in ('loss','gain')]
    t=max(policy['absolute_floor'],policy['relative_target_tolerance']*nominal)
    cross=max(policy['absolute_floor'],policy['relative_between_tolerance']*nominal)
    good=min(a,b)>=policy['min_probability'] and all(v>0 and abs(v-nominal)<=t for v in vals)
    good=good and max(abs(vals[0]-vals[2]),abs(vals[1]-vals[3]))<=cross and measured['sham']['tv']<=policy['sham_tv']
    return rows,dict(original_before=a,alternative_before=b,nominal=nominal,eligible=bool(good),
                     target_tolerance=t,between_tolerance=cross,measured=measured)


def normalize_role(tokenizer, tokens, site):
    doc=tokenizer.decode(tokens.tolist(),return_type='proto')
    func,offsets=first_function(doc.text)
    index,_=surface_index(doc,offsets,func)
    groups,_=bindings(func)
    for name,binder,uses in groups:
        start=offsets[binder.lineno-1]+binder.col_offset
        if name==site['name'] and index.get((start,start+len(name.encode())))==site['binder']:
            is_comprehension=any(isinstance(n,ast.comprehension) and
                                 any(child is binder for child in ast.walk(n.target)) for n in ast.walk(func))
            role='comprehension target' if is_comprehension else 'argument' if isinstance(binder,ast.arg) else 'local assignment'
            return role,type(binder).__name__
    raise ValueError('Cannot verify binding role')


def select_sites(tokenizer, final, events, plan, previous=None):
    specs=plan['identifier']
    screen=[]
    selected=[]
    for member,case in enumerate(plan['cases']):
        terminal=next((i for i,stop in enumerate(events['stop'][:,member]) if stop and events['active'][i,member]),
                      len(events['step'])-1)
        candidates=[]
        for step in specs['steps']:
            if step>=len(events['step']) or terminal<step:
                screen.append(dict(member=member,case=case['id'],step=step,reason='already stopped'))
                continue
            outcome=examine(tokenizer,final[member],events,member,step,terminal)
            screen.append(dict(member=member,case=case['id'],step=step,**outcome))
            for site in outcome['eligible']:
                role,context=normalize_role(tokenizer,final[member],site)
                candidates.append(dict(**site,member=member,case=case['id'],step=step,role=role,context=context))
        if previous is not None:
            ref=next((s for s in previous if s['member']==member),None)
            fields=('case','step','name','alternative','function','role','context')
            candidates=[s for s in candidates if ref and all(s[key]==ref[key] for key in fields)]
        if candidates and len(selected)<specs['max_cases']:
            selected.append(min(candidates,key=lambda s:(s['step'],-s['score'],signature(s))))
    return dict(screen=screen,selected=selected)


def block_readout(canvas, geo):
    s,k,n=geo['start'],geo['width'],geo['length']
    x=np.asarray(canvas)
    src=int(np.count_nonzero(x[s:s+n]==geo['block']))
    dst=int(np.count_nonzero(x[s+k:s+k+n]==geo['block']))
    decl=int(np.count_nonzero(x[s:s+k]==geo['filler']))
    return dict(source_correct=src,destination_correct=dst,declaration_correct=decl,
                source_exact=src==n,destination_exact=dst==n,declaration_exact=decl==k,
                joint_exact=dst==n and decl==k,block_tokens=n,declaration_tokens=k)


def function_text(text, name):
    # Ignore malformed or unrelated functions and never execute surrounding model text.
    lines=text.splitlines(keepends=True)
    for i,line in enumerate(lines):
        if line.startswith('def '+name+'('):
            func,offsets=first_function(''.join(lines[i:]))
            if func is not None and func.name==name and offsets and offsets[0]==0:
                return func, ''.join(lines[i:i+func.end_lineno])
    return None,None


def ast_readout(text, fixture, spec):
    fn,source=function_text(text,fixture['name'])
    if fn is None:
        return dict(parsed=False,block=False,declaration=False,declaration_immediately_before=False,source=None)
    target=ast.dump(ast.parse(textwrap.dedent(fixture['block'])).body[0])
    fill=ast.dump(ast.parse(spec['declaration'].strip()).body[0])
    body=[ast.dump(st) for st in fn.body]
    return dict(parsed=True,block=target in body,declaration=fill in body,
                declaration_immediately_before=any(a==fill and b==target for a,b in zip(body,body[1:])),source=source)


def allowed_for_fixture(source):
    fn=ast.parse(source).body[0]
    allowed=(ast.FunctionDef,ast.arguments,ast.arg,ast.Expr,ast.Constant,ast.Return,ast.Assign,
             ast.Name,ast.Load,ast.Store,ast.If,ast.Compare,ast.Gt,ast.GtE,ast.Lt,ast.LtE,ast.Eq,
             ast.UnaryOp,ast.USub,ast.UAdd,ast.Not,ast.IfExp,ast.Pass,ast.NotEq)
    return (not fn.decorator_list and not fn.args.defaults and not fn.args.kw_defaults and
            len([n for n in ast.walk(fn) if isinstance(n,ast.FunctionDef)])==1 and
            all(isinstance(n,allowed) and (not isinstance(n,ast.Name) or not n.id.startswith('__'))
                for n in ast.walk(fn)))

def balanced_reference(row, groups, target):
    """Prepare the identical, two-name prior for all controlled-binding arms."""
    raw=np.asarray(row,dtype=np.float64)
    scores=raw.copy()
    remainder=np.ones(len(raw),dtype=bool)
    for family in groups:
        remainder[family]=False
    for mask,mass in [(groups[0],target),(groups[1],target),(remainder,1-2*target)]:
        x=raw[mask]
        m=x.max()
        require(np.isfinite(m) and mass>0,'Requested controlled family is masked')
        scores[mask]=x-m-np.log(np.exp(x-m).sum())+np.log(mass)
    return (scores-scores.max()).astype(np.float32).astype(ml_dtypes.bfloat16)


def prepared_binding(tokenizer, fixture, member, step):
    ids=tokenizer.encode(fixture['code'])
    doc=tokenizer.decode(ids,return_type='proto')
    require(doc.text==fixture['code'], 'Binding scaffold tokenization changed')
    fn,offsets=first_function(doc.text)
    require(fn is not None and fn.name==fixture['name'], 'Invalid reference function')
    lookup,inside=surface_index(doc,offsets,fn)
    name=fixture['original']
    group=next(g for g in bindings(fn)[0] if g[0]==name)
    def position(n):
        start=offsets[n.lineno-1]+n.col_offset
        return lookup[start,start+len(name.encode())]
    binder=position(group[1])
    uses=sorted(position(n) for n in group[2])
    mirrors=[2*binder-u for u in uses]
    require((binder,uses,mirrors)==(fixture['binder'],fixture['uses'],fixture['mirrors'])
            and set(mirrors)<=inside and not set(mirrors)&set(uses+[binder]),
            'Binding fixture lost its AST or equal-distance controls')
    site=dict(case=fixture['name'],function=fn.name,name=name,alternative=fixture['alternative'],binder=binder,
              uses=uses,all_uses=uses,mirrors=mirrors,step=step,member=member,role='comprehension target')
    return dict(site=site,families=[names_in_scope(tokenizer,n) for n in (name,fixture['alternative'])],
                preparation='balanced_binding',scaffold=ids)


def natural_geometry(tokenizer, current, terminal, fixture, spec):
    """Extract only a complete current conditional and keep its following code intact."""
    import re
    enddoc=tokenizer.decode(np.asarray(terminal).tolist(),return_type='proto')
    endfn,_=first_function(enddoc.text)
    if endfn is None or endfn.name!=fixture['name']:
        return None,'terminal function unavailable'
    allowed={ast.dump(n) for n in endfn.body if isinstance(n,ast.If)}
    doc=tokenizer.decode(np.asarray(current).tolist(),return_type='proto')
    fn,off=first_function(doc.text)
    if fn is None or fn.name!=fixture['name']:
        return None,'current named function unavailable'
    raw=doc.text.encode()
    if not re.search(rb'(?:^|\n)```(?:python|py)?[ \t]*\n[ \t\r\n]*$',raw[:off[0]],re.I):
        return None,'opening code fence unavailable'
    match=re.search(rb'(?m)^[ \t]*```',raw[off[fn.end_lineno-1]+fn.end_col_offset:])
    if not match:
        return None,'closing fence unavailable'
    fence_end=off[fn.end_lineno-1]+fn.end_col_offset+match.end()
    starts={p.begin:i for i,p in enumerate(doc.pieces) if p.end>p.begin}
    ends={p.end:i+1 for i,p in enumerate(doc.pieces) if p.end>p.begin}
    pad=tokenizer.encode(spec['placeholder'])
    fill=tokenizer.encode(spec['declaration'])
    require(len(pad)==len(fill)==6,'Native reservation width differs')
    for node,following in zip(fn.body,fn.body[1:]):
        if not isinstance(node,ast.If) or not isinstance(following,ast.Return) or ast.dump(node) not in allowed:
            continue
        start_byte,end_byte=off[node.lineno-1],off[node.end_lineno]
        if start_byte not in starts or end_byte not in ends or fence_end not in ends:
            continue
        s,e,z=starts[start_byte],ends[end_byte],ends[fence_end]
        n,k=e-s,len(fill)
        block=list(map(int,current[s:e]))
        block_text=tokenizer.decode(block)
        if not (block_text.startswith('    if ') and block_text.endswith('\n') and
                block_text.encode()==raw[start_byte:end_byte] and n>k and e<z and z+k<=len(current)):
            continue
        donor=next((i for i,t in enumerate(block) if tokenizer.id_to_piece(t).removeprefix('▁')=='if'),None)
        if donor is None or donor>=k:
            continue
        common=np.asarray(current).copy()
        common[e+k:z+k]=np.asarray(current[e:z]).copy()
        common[e:e+k]=pad
        revised=dict(fixture,block=block_text)
        check=ast_readout(tokenizer.decode(common.tolist()),revised,spec)
        if not check['block'] or not check['parsed']:
            continue
        geo=dict(name=fixture['name'],start=s,width=k,length=n,keyword_index=donor,block=block,filler=fill,
                 placeholder=pad,scaffold=common[:z+k].tolist(),common_write_start=e,conditional_ast=ast.dump(node),
                 displaced_tail=np.asarray(current[z:z+k]).tolist(),original_suffix=np.asarray(current[e:z]).tolist(),
                 original_closing_fence_end=z, common_closing_fence_end=z+k)
        return dict(geo=geo,fixture=revised,spec=spec,preparation='native_suffix_reservation'),None
    return None,'no terminal-matching, token-aligned complete if with reserved suffix capacity'


def select_natural(tokenizer, final, native, plan, secondary, previous=None, repeat=False):
    spec=plan['sequence']
    trials=[]
    choice=None
    for member,fixture in zip(secondary['members'],spec['fixtures'],strict=True):
        for step in secondary['steps']:
            if step>=len(native['step']) or native['stop'][:step,member].any() or not native['active'][step,member]:
                trials.append(dict(member=member,step=step,reason='native focus stopped'))
                continue
            context,reason=natural_geometry(tokenizer,native['after'][step-1,member],final[member],fixture,spec)
            trials.append(dict(member=member,step=step,reason=reason,eligible=context is not None))
            if context is None:
                continue
            sig=dict(member=member,step=step,name=fixture['name'],conditional_ast=context['geo']['conditional_ast'])
            if choice is None and (not repeat or sig==previous):
                choice=(sig,context)
    return trials,choice
