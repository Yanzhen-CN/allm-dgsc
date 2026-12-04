"""Two-device CPU check for the native conditional and one-row binding update paths."""
from pathlib import Path
import dataclasses
import tempfile

import jax
import numpy as np
from kauldron import kd
import test_canvas_debugger as fixtures
from exp_code.common.canvas_debugger import CanvasDebugger
from exp_code.positional_intervention.analyze import read_json
from exp_code.positional_intervention.run_batch import ROOT
from exp_code.positional_intervention.viability_tracing import trace_transport
from scripts.direction2_constructs_collect import run_unit


def main():
    assert jax.default_backend()=='cpu' and jax.device_count()==2
    plan=read_json(ROOT/'configs/direction2_constructs.json')
    fixtures.DebuggerTests.setUpClass()
    bare=dataclasses.replace(fixtures.DebuggerTests.loop,canvas_length=16)
    # ChatSampler fills this field when constructing the real native loop.
    loop=dataclasses.replace(bare,sample_from_predictions=dataclasses.replace(bare.sample_from_predictions,
                              text_vocab_size=bare.text_vocab_size))
    tree=fixtures.DebuggerTests.params
    params=jax.tree.map(jax.device_put,tree,kd.sharding.FSDPSharding(min_size_to_shard_mb=0)(tree))
    assert any(not p.is_fully_replicated for p in jax.tree.leaves(params))
    class TinyTokenizer:
        def decode(self,ids): return str(list(ids))
    ctx=dict(site=dict(binder=7,uses=[5,10],mirrors=[9,4]),families=[[1,2],[3,4]],
             preparation='balanced_binding',reference_family_mass=.25,scaffold=[2]*12)
    noop=lambda *args:None
    with jax.set_mesh(kd.sharding.DEVICES_MESH),trace_transport(2) as sites,tempfile.TemporaryDirectory() as tmp:
        engine=CanvasDebugger(sampler=loop,params=params,rng=jax.random.PRNGKey(11),batch_size=1)
        engine.until(1)
        root=engine.state
        report=run_unit(engine,0,Path(tmp)/'unit',plan,'identifier',ctx,{},TinyTokenizer(),noop,noop,noop)
        assert report['status']=='complete' and report['checks']['sham_qualified'] and report['checks']['repeat_full_state_trace_observations_equal'] and engine.state is root
        kwargs=dict(canvas_length=16,max_denoising_steps=4,batch_size=1,cache=None,params=params,rng=jax.random.PRNGKey(11))
        native=np.asarray(loop.sample_next_canvas(**kwargs))
        legacy=np.asarray(bare.sample_next_canvas(**kwargs))
        restored=np.asarray(engine.run().canvas)
        clean=CanvasDebugger(sampler=loop,params=params,rng=jax.random.PRNGKey(11),batch_size=1)
        unchanged=np.asarray(clean.run().canvas)
        print('Renoising vocabulary on bare fixture / matched native loop',bare.sample_from_predictions.text_vocab_size,
              loop.sample_from_predictions.text_vocab_size,'bare vs matched unequal tokens',int(np.sum(legacy!=native)),
              'restored vs fresh unequal tokens',int(np.sum(restored!=unchanged)))
        np.testing.assert_array_equal(restored,unchanged)
        np.testing.assert_array_equal(restored,native)
        print('Two-device FSDP binding, zero-dose control, repeated transfer, native continuation and full restoration passed',sites)


if __name__=='__main__':
    main()
