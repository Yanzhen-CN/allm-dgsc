"""Measure when real native first canvases expose token-aligned complete statements."""
import argparse
import ast
from pathlib import Path
import numpy as np
import sentencepiece as spm
from exp_code.positional_intervention.analyze import read_json,write_json,require,sha256
from scripts.direction2_role_feasibility import first_function
from scripts.direction2_constructs_report import arrays,table


def spans(tok,ids,min_len):
    doc=tok.decode(ids.tolist(),return_type='proto')
    fn,off=first_function(doc.text)
    if fn is None: return None,{}
    start={p.begin:i for i,p in enumerate(doc.pieces) if p.end>p.begin}
    end={p.end:i+1 for i,p in enumerate(doc.pieces) if p.end>p.begin}
    stack=list(fn.body)
    nodes=[]
    while stack:
        n=stack.pop()
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):
            continue
        if isinstance(n,ast.If): nodes.append(n)
        stack.extend(ast.iter_child_nodes(n))
    other=[n for n in fn.body if not isinstance(n,ast.If)
           and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))]
    picked={}
    for kind,choices in [('conditional',nodes),('other_statement',other)]:
        for n in sorted(choices,key=lambda v:(v.lineno,v.col_offset)):
            a,b=off[n.lineno-1],off[n.end_lineno]
            if a not in start or b not in end:continue
            left,right=start[a],end[b]
            want=ids[left:right].tolist()
            raw=doc.text.encode()[a:b]
            if len(want)<min_len or not raw.endswith(b'\n') or tok.decode(want).encode()!=raw:continue
            content=next((i for i,t in enumerate(want) if tok.decode([t]).strip()),None)
            if content is None:continue
            picked[kind]=dict(start=left,end=right,tokens=want,first_content=content,text=raw.decode(),node=type(n).__name__)
            break
    return fn.name,picked


def plot_tracks(out,tracks):
    if tracks:
        from matplotlib import pyplot as plt
        data=np.full((len(tracks),max(len(v) for _,v in tracks)),np.nan)
        for i,(_,v) in enumerate(tracks):data[i,:len(v)]=v
        fig,ax=plt.subplots(figsize=(10,max(3.8,len(tracks)*.44)),layout='constrained')
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e5e5e5')
        im=ax.imshow(data,vmin=0,vmax=1,aspect='auto',cmap=cmap,extent=(.5,data.shape[1]+.5,len(tracks)-.5,-.5),interpolation='nearest')
        ax.set_yticks(range(len(tracks)),[k for k,_ in tracks],fontsize=8)
        ax.set_xlabel('Completed native step');ax.set_ylabel('Native trace')
        ax.set_title('Fraction of terminal statement tokens emitted at their final rows')
        fig.colorbar(im,ax=ax,label='Token agreement')
        fig.text(.012,.004,'Gray cells follow the native stop.',fontsize=8,color='#555555')
        fig.savefig(out/'availability.png',dpi=155);plt.close(fig)


def run(study):
    root=Path(__file__).resolve().parents[1]
    design=read_json(study/'archive_window_plan.json')
    archive=root/design['archive']
    tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(root/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
    out=study/'archive-windows'
    out.mkdir()
    cases=[];allrows=[];sources={};tracks=[]
    for w,path in enumerate(design['paths'],1):
        g=archive/path
        top=archive/path.split('/')[0]
        load=read_json(top/'loading/loading.json')
        require(load['status']=='passed' and load['seed']==design['seed'] and load['batch']==design['cases'],
                'Archive identity differs')
        gate=read_json(g/'gate.json')
        require(gate['status']=='passed' and all(gate['checks'].values()),'Archive gate failed')
        src=[g/k for k in ('gate.json','native_tokens.npy','native_events.npz','debugger_events.npz','debugger_tokens.npy')]
        sources[path]={str(x.relative_to(root)):sha256(x) for x in src}
        final=np.load(g/'native_tokens.npy')[:,:256];events=arrays(g/'native_events.npz');ref=arrays(g/'debugger_events.npz')
        require(np.array_equal(final,np.load(g/'debugger_tokens.npy')) and
                all(np.array_equal(v,ref[k]) for k,v in events.items()),'Archived raw parity mismatch')
        for m,name in enumerate(design['cases']):
            fn,picked=spans(tok,final[m],design['minimum_tokens'])
            terminal=next((i for i,st in enumerate(events['stop'][:,m]) if st and events['active'][i,m]),len(events['step'])-1)
            records={}
            for kind,s in picked.items():
                want=np.array(s['tokens']);start,end=s['start'],s['end'];content=s['first_content']
                require(np.array_equal(events['after'][terminal,m,start:end],want),'Terminal span disagrees with saved native output')
                metrics=[]
                for i in range(terminal+1):
                    require(events['active'][i,m],'Discontinuous native focus activity')
                    moved=[];row=dict(worker=w,case=name,kind=kind,step=i+1)
                    for d in design['offsets']:
                        lo,hi=start+d,end+d
                        if lo<0 or hi>final.shape[1]:continue
                        emitted=events['after'][i,m,lo:hi]==want
                        sampled=events['sampled'][i,m,lo:hi]==want
                        chosen=events['accepted'][i,m,lo:hi]
                        if d==0:
                            row.update(emitted_fraction=float(emitted.mean()),sampled_fraction=float(sampled.mean()),
                                       emitted_exact=bool(emitted.all()),sampled_exact=bool(sampled.all()),
                                       all_accepted=bool(chosen.all()),accepted_exact=bool(chosen.all() and emitted.all()),
                                       anchor_emitted=bool(emitted[content]),anchor_sampled=bool(sampled[content]))
                        elif emitted.all():
                            moved.append(d)
                    row['other_exact_offsets']=moved
                    metrics.append(row)
                def first(key):
                    return next((r['step'] for r in metrics if r[key]),None)
                rec=dict(**s,first_emitted=first('emitted_exact'),first_sampled=first('sampled_exact'),
                         first_all_accepted=first('accepted_exact'),first_anchor_emitted=first('anchor_emitted'),
                         exposed_before_stop=any(r['emitted_exact'] for r in metrics[:-1]),
                         exact_away_from_terminal_rows=any(r['other_exact_offsets'] for r in metrics),
                         opportunities_after_first_full=terminal+1-first('emitted_exact'))
                records[kind]=rec
                allrows.extend(metrics)
                tracks.append((f"P{w} · {name} · {s['node']}",[r['emitted_fraction'] for r in metrics]))
            cases.append(dict(worker=w,case=name,function=fn,terminal=terminal+1,
                              native_reason='adaptive' if events['stop'][terminal,m] else 'step_cap',spans=records))
    write_json(out/'summary.json',dict(design_sha256=sha256(study/'archive_window_plan.json'),sources=sources,units=cases))
    table(out/'trajectories.csv',allrows)
    plot_tracks(out,tracks)
    print('Archived prompts',len(set(r['case'] for r in cases)),'process × prompt units',len(cases),
          'conditional / other spans',*[sum(k in r['spans'] for r in cases) for k in ('conditional','other_statement')])



def verify_static_relocation(study):
    from exp_code.baselines.scoring import score_mbpp
    from scripts.direction2_constructs_report import late_function_score
    from scripts.direction2_constructs_ops import edited_canvas,ast_readout,block_readout
    root=Path(__file__).resolve().parents[1]
    out=study/'archive-windows'/'mbpp464-static.json'
    require(not out.exists(),'Static evidence already exists')
    data=read_json(root/'configs/debugger_run.json')['plans']['mbpp']['cases'][1]
    rules=read_json(study/'late_path_readout.json')
    design=read_json(study/'late_design.json');archive=read_json(study/'archive_window_plan.json')
    seq=read_json(study/'design.json')['sequence']
    require(data['id']==rules['case']==design['case'],'Foreign function tests')
    tok=spm.SentencePieceProcessor(model_file=str(Path(read_json(root/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'))
    fixture=dict(name=design['function'],block=design['condition'])
    units=[]
    for row in read_json(study/'archive-windows/late-eligibility.json'):
        if row['selected'] is None:continue
        t=row['selected'];m=design['focus'];geo=row['geometry']
        path=root/archive['archive']/row['archived_process']/'native_events.npz'
        require(sha256(path)==row['native_sha256'],'Archive events changed')
        ev=arrays(path);native=ev['after'][t-1,m]
        variants={'native_breakpoint':native,'native_next_unedited':ev['after'][t,m]}
        for arm in seq['branches']:
            variants[arm]=edited_canvas(np.array(geo['scaffold']),geo,arm)
        arms={}
        for arm,ids in variants.items():
            text=tok.decode(ids.tolist())
            fn=ast_readout(text,fixture,seq)
            arms[arm]=dict(structure=fn,geometry=block_readout(ids,geo),
                           published_examples=[late_function_score(text,(a,)) for a in data['tests']],
                           **{name:late_function_score(text,(test,)) for name,test in rules['tests'].items()})
        units.append(dict(archived_gate=row['archived_process'],completed_step=t,start=geo['start'],
                          target=geo['start']+geo['width'],tokens=geo['length'],arms=arms))
    reference={name:score_mbpp(data['reference'],[test])['status'] for name,test in rules['tests'].items()}
    write_json(out,dict(readout_sha256=sha256(study/'late_path_readout.json'),reference_empty_case=reference,units=units,
               scope='Archive input and observed unedited next native step. Treatment rows are imposed states before any denoiser call.'))
    print('Archive functional relocation checks',[(u['completed_step'],u['arms']['block_and_declaration']['published_examples']) for u in units],reference)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--verify-static',action='store_true')
    a=cli.parse_args()
    if a.verify_static:verify_static_relocation(a.study)
    else:run(a.study)
