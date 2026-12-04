"""Reproduce the independent SC projection with one read of the checkpoint's single Zarr chunk."""

import argparse
from pathlib import Path
from unittest.mock import patch

import tensorstore as ts

from exp_code.positional_intervention.analyze import read_json, require, sha256
from exp_code.positional_intervention.run_batch import ROOT
from exp_code.positional_intervention.viability_representation import project


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    study=parser.parse_args().study.resolve()
    config=read_json(study/'plan.json')['config']
    checkpoint=Path(read_json(ROOT/read_json(ROOT/config['pilot'])['run_config'])['checkpoint'])
    require((study/'representation/census.json').is_file() and not (study/'representation/projection.json').exists(),
            'Expected the completed census and an unfinished projection')
    require(sha256(study/'representation_plan.json')==(study/'representation_plan.sha256').read_text().strip(),
            'Representation specification changed')
    original=ts.open
    def load_once(spec,**kwargs):
        require(spec['path']=='embedder.input_embedding' and spec['kvstore']['base']['path']==str(checkpoint)+'/',
                'Unexpected tensor requested')
        store=original(spec,**kwargs).result()
        host=ts.array(store.read().result())
        print('ONE_TABLE_READ',host.shape,host.dtype,flush=True)
        return ts.Future(host)
    with patch.object(ts,'open',load_once):
        project(study,config,checkpoint)
    print('CHECKPOINT_PROJECTION_COMPLETE',flush=True)


if __name__=='__main__':
    main()
