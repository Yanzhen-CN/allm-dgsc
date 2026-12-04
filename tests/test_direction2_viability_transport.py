import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np
import test_canvas_debugger as fixtures
from exp_code.common.canvas_debugger import CanvasDebugger
from exp_code.positional_intervention.analyze import validate_probe
from exp_code.positional_intervention.resident_position import probe
from exp_code.positional_intervention.viability_tracing import sequential_record, trace_transport


class TransportTests(unittest.TestCase):
    def test_rejects_out_of_order(self):
        class Recorder:
            events = []
        with self.assertRaisesRegex(RuntimeError, 'Out-of-order'):
            sequential_record(Recorder(), 1)

    @unittest.skipUnless(jax.default_backend()=='cpu' and jax.device_count()==2, 'requires two logical CPU devices')
    def test_sharded_native_and_paired_controls(self):
        from kauldron import kd
        fixtures.DebuggerTests.setUpClass()
        loop = fixtures.DebuggerTests.loop
        tree = fixtures.DebuggerTests.params
        layout = kd.sharding.FSDPSharding(min_size_to_shard_mb=0)(tree)
        params = jax.tree.map(jax.device_put, tree, layout)
        class Tokenizer:
            def decode(self, ids):
                return str(np.asarray(ids).tolist())
        with jax.set_mesh(kd.sharding.DEVICES_MESH), trace_transport(2) as sites, tempfile.TemporaryDirectory() as tmp:
            rng=jax.random.PRNGKey(11)
            native=loop.sample_next_canvas(canvas_length=3,max_denoising_steps=4,batch_size=1,cache=None,params=params,rng=rng)
            e=CanvasDebugger(sampler=loop,params=params,rng=rng,batch_size=1)
            e.until(1)
            report=probe(e,source=0,target=1,token=0,fraction=.4,horizon=2,batch=0,
                         case_id='tiny:1',seed=11,tokenizer=Tokenizer(),output=Path(tmp)/'probe',host_controls=True)
            validate_probe(Path(tmp)/'probe')
            np.testing.assert_array_equal(e.run().canvas,native)
            self.assertTrue(report['restored_base_state'] and all(report['checks'].values()))
            self.assertIn('exp_code.common.acceptance_trace.AcceptanceRecorder.record',sites)
