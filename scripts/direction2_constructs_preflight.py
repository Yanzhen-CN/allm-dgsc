"""Check code-level equivalence of the imposed scaffolds and baseline-only archival availability."""
import argparse
from pathlib import Path
import numpy as np
import sentencepiece as spm
from exp_code.positional_intervention.analyze import read_json, require, sha256, write_json
from scripts.direction2_constructs_ops import (geometry, edited_canvas, ast_readout,
    block_readout, natural_geometry, first_function)
from scripts.direction2_constructs_report import functional,arrays


def preflight(study,out):
    root=Path(__file__).resolve().parents[1]
    plan=read_json(study/'design.json')
    seq=plan['sequence']
    secondary=read_json(study/'secondary_design.json')
    source=root/'outputs/direction2-viability-20261202-145132/job-14234452/primary_1/mbpp-277'
    gate=source/'mbpp_gate'
    paths=[source/'case.json',gate/'gate.json',gate/'native_tokens.npy',gate/'native_events.npz',
           gate/'traced_native_tokens.npy',gate/'debugger_tokens.npy',gate/'debugger_events.npz']
    inputs={str(p.relative_to(root)):sha256(p) for p in paths}
    require(all(read_json(gate/'gate.json')['checks'].values()),'Archive parity was not passed')
    native=arrays(gate/'native_events.npz')
    debugger=arrays(gate/'debugger_events.npz')
    require(all(np.array_equal(v,debugger[k]) for k,v in native.items()),'Archive native trace mismatch')
    tokens=np.load(gate/'native_tokens.npy')
    require(np.array_equal(tokens,np.load(gate/'traced_native_tokens.npy')) and
            np.array_equal(tokens[:,:256],np.load(gate/'debugger_tokens.npy')),'Archive native tokens mismatch')
    model=Path(read_json(root/'configs/debugger_run.json')['checkpoint'])/'tokenizer.model'
    tok=spm.SentencePieceProcessor(model_file=str(model))
    fixtures={}
    for f in seq['fixtures']:
        g=geometry(tok,f,seq)
        base=np.array(g['scaffold'])
        arms={}
        for arm in seq['branches']:
            ids=edited_canvas(base,g,arm)
            text=tok.decode(ids.tolist())
            ast=ast_readout(text,f,seq)
            arms[arm]=dict(text=text,structure=ast,geometry=block_readout(ids,g),
                           tests=functional(ast['source'],tuple(f['tests'])),
                           changed_rows=np.flatnonzero(ids!=base).tolist())
        require(all(arms[k]['tests']=='passed' for k in ('scaffold','self_copy','block_and_declaration','repeat_combined')),
                'A complete scaffold or intended relocation changes the registered test behavior')
        fixtures[f['name']]=arms
    observations=[]
    for m,c in enumerate(read_json(source/'case.json')['batch']):
        fn,_=first_function(tok.decode(tokens[m,:256].tolist()))
        possible=[]
        for t in secondary['natural_sequence']['steps']:
            if native['stop'][:t,m].any() or t>=len(native['step']) or not native['active'][t,m]:
                possible.append(dict(step=t,reason='focus already stopped'));continue
            if fn is None:
                possible.append(dict(step=t,reason='no complete terminal function'));continue
            ctx,why=natural_geometry(tok,native['after'][t-1,m],tokens[m,:256],dict(name=fn.name),seq)
            possible.append(dict(step=t,reason=why,eligible=ctx is not None,
                                 source=ctx['geo']['start'] if ctx else None,
                                 block_tokens=ctx['geo']['length'] if ctx else None))
        observations.append(dict(case=c['id'],terminal_function=fn.name if fn else None,steps=possible,
                                 eligible=any(p.get('eligible') for p in possible)))
    out.mkdir()
    write_json(out/'preflight.json',dict(fixture_inputs=fixtures,archive=observations,input_hashes=inputs,
               tokenizer_sha256=sha256(model),cases=len(observations),eligible_cases=sum(o['eligible'] for o in observations),
               scope='CPU tests of the imposed inputs; archival screen uses only unchanged historical MBPP outputs.'))
    print('Static fixture checks', [(f,v['block_and_declaration']['tests']) for f,v in fixtures.items()])
    print('Archived native opportunities',sum(o['eligible'] for o in observations),'/',len(observations))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    preflight(args.study,args.out)
