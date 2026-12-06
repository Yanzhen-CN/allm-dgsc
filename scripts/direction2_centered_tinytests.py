"""CPU-only regression tests for the separate centered-dose confirmation."""

import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np
import test_canvas_debugger as fixtures

from exp_code.common.canvas_debugger import CanvasDebugger
from exp_code.positional_intervention import resident_position as pos
from exp_code.positional_intervention.analyze import read_json,write_json
from exp_code.positional_intervention.batch_gates import save_events
from exp_code.positional_intervention.position_math import probabilities,relocate_rows
from exp_code.positional_intervention.run_viability import check_device_doses
from exp_code.positional_intervention.viability_device import CONFIG
from scripts.direction2_centered_trial import calibrated,centered,sham_controls


class CenteredTests(unittest.TestCase):
    def test_representation_preserves_ideal_and_no_op(self):
        rows=np.array([[29,30,27,-np.inf],[30,29,28,-np.inf]],np.float32)
        expected,_=relocate_rows(rows,0,.4)
        with centered():
            after,record=pos.relocate_rows(rows,0,.4)
            np.testing.assert_allclose(probabilities(expected),probabilities(after),atol=1e-14)
            np.testing.assert_equal(after.max(axis=1),0)
            self.assertFalse(record['exact_noop'])
            self.assertTrue(pos.relocate_rows(rows,0,0)[1]['exact_noop'])
        with centered(sham=True):
            self.assertFalse(pos.relocate_rows(rows,0,0)[1]['exact_noop'])
            with self.assertRaises(ValueError):
                pos.relocate_rows(rows,0,.5)
        self.assertIs(pos.relocate_rows,relocate_rows)

    def test_device_sham_and_matched_edits_restore(self):
        fixtures.DebuggerTests.setUpClass()
        loop=dataclasses.replace(fixtures.DebuggerTests.loop,canvas_length=18)
        def fresh():
            return CanvasDebugger(sampler=loop,params=fixtures.DebuggerTests.params,rng=jax.random.PRNGKey(11),batch_size=1)
        class Tokenizer:
            def decode(self,ids):
                return str(np.asarray(ids).tolist())
        engine,control=fresh(),fresh()
        engine.until(1)
        control.run()
        rows=np.asarray(engine.state.sc_logits[0,8:10],dtype=np.float32)
        token=int(np.argmax(probabilities(rows).min(axis=0)))
        site=dict(left=8,right=9,token=token,neighbors=[i for i in range(4) if i!=token][:3])
        cfg={**read_json(CONFIG),'step':1,'horizon':2}
        plan=calibrated(rows,site,cfg)
        self.assertTrue(plan['eligible'])
        base=engine.state
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            events=control.recorder.events
            save_events(root/'native_events.npz',events)
            write_json(root/'gate.json',dict(focus_stop_step=next((e['step']+1 for e in events if e['stop'][0]),None)))
            sham=sham_controls(engine,Tokenizer(),site,'tiny:1',11,0,cfg,root/'shams',root)
            self.assertTrue(sham['repeat_exact'] and sham['restored'])
            self.assertEqual(sham['passed'],all(sham['checks'].values()))
            self.assertTrue(sham['checks']['immediate_tv_within_tolerance'])
            self.assertIs(engine.state,base)
            if str(base.sc_logits.dtype)=='bfloat16':
                with centered():
                    check_device_doses(engine,root,dict(site=site,calibration=plan),0,cfg)
                self.assertTrue(read_json(root/'device_doses.json')['dose']['eligible'])
            with patch.object(pos,'move',side_effect=ValueError('interrupted')):
                with self.assertRaisesRegex(ValueError,'interrupted'):
                    sham_controls(engine,Tokenizer(),site,'tiny:1',11,0,cfg,root/'interrupted',root)
            self.assertIs(engine.state,base)
            self.assertFalse(engine.snapshots)


if __name__=='__main__':
    unittest.main()
