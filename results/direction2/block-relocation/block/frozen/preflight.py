"""Check the scientific fixture on archived untreated traces, before requesting GPU time."""
from pathlib import Path
import numpy as np
import sentencepiece as spm

from block_sc import ROOT,STUDY,eligibility,layout,matches,protocol
from exp_code.positional_intervention.analyze import read_json,require,sha256,write_json
from scripts.direction2_constructs_ops import function_text
from scripts.direction2_constructs_report import functional


def preflight():
    p=protocol()
    parent=ROOT/p['parent']
    cases=read_json(parent/'design.json')['sequence']['fixtures']
    tests=tuple(next(f['tests'] for f in cases if f['name']==p['case']))
    checkpoint=Path(read_json(ROOT/'configs/debugger_run.json')['checkpoint'])
    tok=spm.SentencePieceProcessor(model_file=str(checkpoint/'tokenizer.model'))
    screens=[]
    for index in p['workers']:
        source=parent/('job-'+p['historical_job'])/f'worker_{index}/custom_gate/native_events.npz'
        require(sha256(source)==p['reference_hashes'][str(source.relative_to(ROOT))],'Changed archive')
        with np.load(source,allow_pickle=False) as file:
            trace={k:file[k] for k in file.files}
        screen=eligibility(trace,p)
        require(screen['native_left'] and screen['reserved_right'],'Historical selection changed')
        native=trace['after'][p['step']-1,p['member']]
        variants={}
        for name in p['order'][str(index)]:
            g=layout(p,name,screen['end'])
            baseline=native[g['prep']]
            moved=baseline[g['move']]
            require(matches(moved,g,p)['region']==len(g['target']),'Incomplete target')
            results={}
            for title,ids in [('baseline',baseline),('moved',moved)]:
                _,fn=function_text(tok.decode(ids.tolist()),p['case'])
                result=functional(fn,tests)
                require(result=='passed','Fixture functional tests failed')
                results[title]=dict(function=fn,fixture_tests=result)
            variants[name]=dict(source=g['conditional_source'],destination=g['conditional_target'],geometry=g,
                                common_changed=np.flatnonzero(baseline!=native).tolist(),
                                treatment_changed=np.flatnonzero(moved!=baseline).tolist(),**results)
        screens.append(dict(worker=index,case=p['case'],eligibility=screen,layouts=variants,source_sha256=sha256(source)))
    return dict(status='passed',scope='archived untreated states and imposed canvas only',historical_job=p['historical_job'],
                tokenizer_sha256=sha256(checkpoint/'tokenizer.model'),protocol_sha256=sha256(STUDY/'protocol.json'),workers=screens)


if __name__=='__main__':
    import sys
    out=Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    write_json(out,preflight())
