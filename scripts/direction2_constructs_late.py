"""Optional in-situ relocation of a wholly accepted MBPP464 conditional."""
import ast
import copy
import gc
from pathlib import Path
import textwrap
import numpy as np
import sentencepiece as spm

from exp_code.positional_intervention.analyze import read_json,write_json,require,sha256
from exp_code.positional_intervention.run_batch import ROOT,TimeLimit
from scripts.direction2_constructs_ops import first_function,edited_canvas


def source_span(tok,ids,design):
    doc=tok.decode(np.asarray(ids).tolist(),return_type='proto')
    fn,offsets=first_function(doc.text)
    if fn is None or fn.name!=design['function']:
        return None,'named function unavailable'
    expected=ast.dump(ast.parse(textwrap.dedent(design['condition'])).body[0])
    targets=[n for n in fn.body if isinstance(n,ast.If) and ast.dump(n)==expected]
    if len(targets)!=1:
        return None,'registered top-level if absent or ambiguous'
    names={n.id for n in ast.walk(fn) if isinstance(n,ast.Name)}|{n.arg for n in ast.walk(fn) if isinstance(n,ast.arg)}
    if names&{'dummy','spare'}:
        return None,'scratch name already present in native function'
    node=targets[0]
    start_byte,end_byte=offsets[node.lineno-1],offsets[node.end_lineno]
    starts={p.begin:i for i,p in enumerate(doc.pieces) if p.end>p.begin}
    ends={p.end:i+1 for i,p in enumerate(doc.pieces) if p.end>p.begin}
    if start_byte not in starts or end_byte not in ends:
        return None,'unaligned conditional boundaries'
    s,e=starts[start_byte],ends[end_byte]
    if tok.decode(np.asarray(ids[s:e]).tolist())!=design['condition']:
        return None,'native token spelling differs from registered complete conditional'
    fn_end=offsets[fn.end_lineno-1]+fn.end_col_offset
    occupied=next((i+1 for i,p in enumerate(doc.pieces) if p.begin<fn_end<=p.end),None)
    if occupied is None or occupied>len(ids)-design['shift']:
        return None,'tail reservation would discard target function tokens'
    return (s,e,fn,occupied),None


def without_scratch(fn,name):
    clean=copy.deepcopy(fn)
    sample=ast.dump(ast.parse(name+' = 0').body[0])
    body=[n for n in clean.body if ast.dump(n)!=sample]
    if len(clean.body)-len(body)!=1:
        return None
    clean.body=body
    return ast.dump(clean)


def candidate(tok,current,terminal,accepted,design,spec):
    source,reason=source_span(tok,terminal,design)
    if not source:
        return None,'terminal '+reason
    here,reason=source_span(tok,current,design)
    if not here:
        return None,'current '+reason
    s,e,fn,occupied=here
    if (s,e)!=source[:2] or not np.array_equal(current[s:e],terminal[s:e]) or not np.all(accepted[s:e]):
        return None,'whole terminal block not accepted at those native rows'
    block=np.asarray(current[s:e]).tolist()
    k=design['shift']
    fill,pad=tok.encode(spec['declaration']),tok.encode(spec['placeholder'])
    require(len(fill)==len(pad)==k and len(block)>k,'Changed native reservation geometry')
    common=np.array(current,copy=True)
    common[e+k:]=current[e:-k].copy()
    common[e:e+k]=pad
    kw=next(i for i,t in enumerate(block) if tok.id_to_piece(t).removeprefix('▁')=='if')
    geo=dict(name=design['function'],start=s,length=e-s,width=k,keyword_index=kw,block=block,filler=fill,
             placeholder=pad,scaffold=common.tolist(),common_write_start=e,original_function_end=occupied,
             original_suffix=current[e:-k].tolist(),displaced_tail=current[-k:].tolist())
    combined=edited_canvas(common,geo,'block_and_declaration')
    for canvas,name in ((common,'spare'),(combined,'dummy')):
        changed,_=first_function(tok.decode(canvas.tolist()))
        if changed is None or changed.name!=fn.name or without_scratch(changed,name)!=ast.dump(fn):
            return None,'shared suffix preparation or combined placement changes another part of the native function AST'
    return geo,None


def select(tok,final,events,design,spec):
    m=design['focus']
    screen=[];chosen=None
    for t in range(design['min_step'],design['max_step']+1):
        if t>=len(events['step']) or events['stop'][:t,m].any() or not events['active'][t,m]:
            screen.append(dict(step=t,eligible=False,reason='native focus stopped'))
            continue
        g,why=candidate(tok,events['after'][t-1,m],final[m],events['accepted'][t-1,m],design,spec)
        screen.append(dict(step=t,eligible=g is not None,reason=why,start=g['start'] if g else None))
        if g is not None and chosen is None:
            chosen=(t,g)
    return chosen,screen


def collect_late(chat,previous,plan,study,folder,index,status,save,guard,memory):
    from exp_code.semantic_intervention.debug_console import prepare_canvas
    from exp_code.positional_intervention.batch_gates import breakpoint_identity
    from exp_code.positional_intervention.memory_audit import release_engine
    from scripts.direction2_constructs_collect import run_unit,native_prefix
    design=read_json(study/'late_design.json')
    require(sha256(study/'late_design.json')==sha256(ROOT/'configs/direction2_constructs_late.json'),
            'Late native conditional specification changed')
    out=folder/'late_mbpp'
    out.mkdir()
    g=folder/'original_mbpp_gate'
    loading=read_json(folder/'loading/loading.json')
    m=design['focus']
    require(loading['batch'][m]==design['case'] and loading['seed']==design['seed'] and
            read_json(g/'gate.json')['status']=='passed','Late arm requires passed original MBPP identity')
    tok=spm.SentencePieceProcessor(model_file=str(Path(previous['checkpoint'])/'tokenizer.model'))
    with np.load(g/'native_events.npz') as data:
        native={k:data[k] for k in data.files}
    final=np.load(g/'native_tokens.npy')[:,:256]
    chosen,screen=select(tok,final,native,design,plan['sequence'])
    rec=dict(status='screened',case=design['case'],member=m,seed=design['seed'],screen=screen,
             selected_step=(chosen[0] if chosen else None),native_events_sha256=sha256(g/'native_events.npz'))
    def record():
        write_json(out/'late.json',rec)
        status['late']=dict(status=rec['status'],selected_step=rec['selected_step'],file='late_mbpp/late.json')
        save('late_native_'+rec['status'])
    record()
    if not chosen:
        rec['status']='skipped_native_eligibility';record();return
    t,geo=chosen
    threshold=design[f'worker{index}_min_remaining_seconds']
    engine=None
    try:
        remaining=guard('optional native conditional',0)
        rec.update(admission_seconds=remaining,required_seconds=threshold)
        if remaining<threshold:
            rec['status']='skipped_scheduler_time';record();return
        guard('original MBPP native breakpoint reconstruction',220)
        engine,initial=prepare_canvas(chat,loading['rendered_prompts'],design['seed'])
        engine.until(2)
        identity=breakpoint_identity(engine,initial)
        require(identity==read_json(g/'prefill_1_full_identity.json')==read_json(g/'prefill_2_full_identity.json'),
                'Fresh late-arm breakpoint does not match original gated batch')
        write_json(out/'step2_identity.json',identity)
        engine.until(t)
        native_prefix(engine,native)
        require(engine.state.step==t and not bool(engine.state.done[m]),'Late native target unavailable in reconstruction')
        context=dict(geo=geo,fixture=dict(name=design['function'],block=design['condition']),spec=plan['sequence'],
                     preparation='native_suffix_reservation')
        rec['status']='collecting';record()
        unit=run_unit(engine,m,out/'sequence_check_value',plan,'sequence',context,native,tok,save,guard,memory)
        rec.update(status=unit['status'],branch_count=len(unit['branches']),checks=unit['checks'])
        record()
    except TimeLimit as e:
        rec.update(status='partial_scheduler_time',error=str(e));record()
    except BaseException as e:
        rec.update(status='failed',error=repr(e));record()
        raise
    finally:
        if engine is not None:release_engine(engine)
        gc.collect()


def archive_calibration(study,out):
    plan=read_json(study/'design.json');cfg=read_json(study/'late_design.json')
    arc=read_json(study/'archive_window_plan.json')
    tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
    result=[]
    for path in arc['paths']:
        g=ROOT/arc['archive']/path
        with np.load(g/'native_events.npz') as data:
            events={k:data[k] for k in data.files}
        choice,screen=select(tok,np.load(g/'native_tokens.npy')[:,:256],events,cfg,plan['sequence'])
        result.append(dict(archived_process=path,selected=choice[0] if choice else None,
                           geometry=choice[1] if choice else None,screen=screen,native_sha256=sha256(g/'native_events.npz')))
    write_json(out,result)
    print('Historical pre-treatment eligible steps', [r['selected'] for r in result])


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    archive_calibration(a.study,a.out)
