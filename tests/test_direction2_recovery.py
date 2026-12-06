"""Lifecycle changes preserve the tiny-model branches and shared weights."""
import copy
import gc
import json
from pathlib import Path
import tempfile
import unittest

import jax
import numpy as np
import test_canvas_debugger as fixtures
from exp_code.positional_intervention.memory_audit import MemoryAudit, release_engine, state_signature
from exp_code.positional_intervention.recover_batch import compatible_bases
from exp_code.positional_intervention.resident_position import probe
from exp_code.positional_intervention.analyze import validate_probe, BRANCHES


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DebuggerTests.setUpClass()

    def test_lifecycle_compatibility_does_not_allow_scientific_changes(self):
        base={'source_files':{'exp_code/positional_intervention/position_math.py':'a',
            'exp_code/positional_intervention/run_batch.py':'b'}, 'source_sha256':'old', 'seed':100008}
        updated=copy.deepcopy(base)
        updated['source_files']['exp_code/positional_intervention/run_batch.py']='c'
        self.assertEqual(len(compatible_bases(base,updated)),1)
        updated['source_files']['exp_code/positional_intervention/position_math.py']='d'
        with self.assertRaises(ValueError): compatible_bases(base,updated)
        updated=copy.deepcopy(base);updated['seed']=1
        with self.assertRaises(ValueError): compatible_bases(base,updated)

    def test_host_control_identities_preserve_all_branch_outputs(self):
        class Tokenizer:
            def decode(self,ids): return str(np.asarray(ids).tolist())
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for host_controls in (False,True):
                engine=fixtures.DebuggerTests().engine();engine.until(1)
                folder=Path(directory)/str(host_controls);paths.append(folder)
                result=probe(engine,source=0,target=1,token=0,fraction=1.,horizon=2,batch=0,
                    case_id='tiny:1',seed=11,tokenizer=Tokenizer(),output=folder,
                    neighbors=[1],host_controls=host_controls)
                self.assertEqual(result['status'],'passed');validate_probe(folder)
                params=engine.params
                release_engine(engine)
                self.assertIsNone(engine.state);self.assertIsNone(engine.cache)
                self.assertFalse(engine.snapshots)
                self.assertTrue(all(not a.is_deleted() for a in jax.tree.leaves(params)))
                del engine;gc.collect()
            for branch in BRANCHES:
                self.assertEqual((paths[0]/branch/'position_probabilities.csv').read_bytes(),
                                 (paths[1]/branch/'position_probabilities.csv').read_bytes())

    def test_full_state_signature_catches_rng_and_logits_and_is_chunk_independent(self):
        import dataclasses
        engine=fixtures.DebuggerTests().engine();engine.until(1)
        first=state_signature(engine.state,8)
        self.assertEqual(first,state_signature(engine.state,1024))
        changed=dataclasses.replace(engine.state,rng=jax.random.PRNGKey(999))
        self.assertNotEqual(first,state_signature(changed,8))
        logits = np.array(engine.state.sc_logits, copy=True)
        logits[0, 0, 0] += 1
        changed = dataclasses.replace(engine.state, sc_logits=logits)
        self.assertNotEqual(first,state_signature(changed,8))
        with tempfile.TemporaryDirectory() as directory:
            audit=MemoryAudit(Path(directory)/'memory.jsonl')
            audit('before_release',engine)
            release_engine(engine)
            audit('after_release')
            events=[json.loads(line) for line in audit.path.read_text().splitlines()]
            self.assertTrue(all(e['synchronized'] for e in events))
            self.assertTrue(any(e['cache_bytes']==0 and e['state_bytes']==0 for e in events[-1]['debuggers']))


if __name__=='__main__': unittest.main()
