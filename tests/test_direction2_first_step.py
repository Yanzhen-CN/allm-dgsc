"""Bounded transfer, native-neutral observation, restoration and failure tests."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch,MagicMock
import jax.numpy as jnp
import numpy as np
import test_canvas_debugger as fixtures
from gemma.diffusion import _early_stopping
from exp_code.positional_intervention.early_capture import (
    array_hash,tree_hash,full_identity,acceptance_arrays,run_early_controls,capture_compilation)
from exp_code.positional_intervention.batch_gates import breakpoint_identity,save_events
from exp_code.positional_intervention.run_early_repro import check_early_config,worker,supervise
from exp_code.positional_intervention.analyze_early_repro import compare_early,analyze


class FirstStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixtures.DebuggerTests.setUpClass()
    def engine_and_native(self,folder,sampler=None):
        engine=fixtures.DebuggerTests().engine(sampler);initial=engine.state;engine.save('original')
        engine.run();save_events(folder/'native.npz',engine.recorder.events);engine.restore('original')
        return engine,initial
    def early(self,engine,initial,folder,**kwargs):
        return run_early_controls(engine,initial,output=folder/'early',positions=[0,1],focus=0,
            native_events=folder/'native.npz',chunk_bytes=32,**kwargs)
    def test_bf16_hash_matches_bytes_and_chunk_independent(self):
        array=jnp.arange(300,dtype=jnp.bfloat16).reshape(10,30)
        expected=hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
        self.assertEqual(array_hash(array,32)['sha256'],expected)
        self.assertEqual(array_hash(array,32),array_hash(array,128))
    def test_hash_host_transfer_bound_and_scalar_leaves(self):
        value=np.arange(1000,dtype=np.float32);original=np.asarray;sizes=[]
        def asarray(part,*args,**kwargs):
            host=original(part,*args,**kwargs);sizes.append(host.nbytes);return host
        with patch('exp_code.positional_intervention.early_capture.np.asarray',side_effect=asarray):
            array_hash(value,64)
        self.assertLessEqual(max(sizes),64)
        self.assertEqual(array_hash(3)['dtype'],str(np.asarray(3).dtype))
        with self.assertRaises(ValueError):array_hash(value,0)
    def test_streamed_identity_matches_existing_complete_schema(self):
        engine=fixtures.DebuggerTests().engine();initial=engine.state
        self.assertEqual(full_identity(engine,initial,32),breakpoint_identity(engine,initial))
        engine.step()
        self.assertEqual(full_identity(engine,initial,32),breakpoint_identity(engine,initial))
    def test_native_neutrality_and_all_early_captures(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);engine,initial=self.engine_and_native(folder);base=engine.state
            result=self.early(engine,initial,folder)
            self.assertEqual(result['status'],'passed');self.assertTrue(all(result['checks'].values()))
            self.assertEqual(set(result['branches']),{'baseline','instrumented','repeat_baseline'})
            for step in (0,1,2):
                identity=json.loads((folder/f'early/instrumented/step_{step}/identity.json').read_text())
                self.assertEqual(identity['step'],step)
            with np.load(folder/'early/instrumented/step_1/prediction_rows.npz') as data:
                self.assertEqual(data['logits'].shape,(1,2,32));self.assertEqual(data['logits'].dtype,np.float32)
            self.assertIs(engine.state,base);self.assertEqual(set(engine.snapshots),{'original'})
    def test_capture_failure_restores_and_preserves_completed_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);engine,initial=self.engine_and_native(folder);base=engine.state
            with patch('exp_code.positional_intervention.early_capture.capture_step',side_effect=RuntimeError('capture failure')):
                with self.assertRaisesRegex(RuntimeError,'capture failure'):self.early(engine,initial,folder)
            result=json.loads((folder/'early/controls.json').read_text())
            self.assertEqual(result['status'],'failed');self.assertEqual(set(result['branches']),{'baseline'})
            self.assertTrue(result['restored_state'] and result['restored_cache'] and result['restored_trace'])
            self.assertIs(engine.state,base)
    def test_native_mismatch_blocks_further_branches(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);engine,initial=self.engine_and_native(folder)
            with np.load(folder/'native.npz') as z:data={k:z[k] for k in z.files}
            data['accepted'][0,0,0]=~data['accepted'][0,0,0];np.savez_compressed(folder/'native.npz',**data)
            with self.assertRaisesRegex(AssertionError,'neutrality/native parity'):self.early(engine,initial,folder)
            result=json.loads((folder/'early/controls.json').read_text())
            self.assertFalse(result['checks']['early_baseline_matches_native']);self.assertEqual(set(result['branches']),{'baseline'})
    def test_native_early_stop_is_retained_not_filled_to_step2(self):
        sampler=dataclasses.replace(fixtures.DebuggerTests.loop,early_stop_fn=_early_stopping.EntropyEarlyStop(entropy_threshold=100.))
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);engine,initial=self.engine_and_native(folder,sampler)
            result=self.early(engine,initial,folder)
            for branch in result['branches'].values():
                self.assertEqual(branch['completed_step'],1);self.assertTrue(branch['focus_stopped'])
                self.assertEqual(branch['stop_reason'],'adaptive_all')
            self.assertFalse((folder/'early/instrumented/step_2').exists())
    def test_entropy_ties_are_stable_and_host_prefix_labelled(self):
        event=dict(entropy=np.array([[.2,.1,.1]],dtype=np.float32),
            before=np.zeros((1,3),int),sampled=np.ones((1,3),int),accepted=np.array([[False,True,True]]),
            after=np.ones((1,3),int),active=np.array([True]),stop=np.array([False]),current=np.array([1.]),target=np.array([.9]))
        data=acceptance_arrays(event,.1)
        np.testing.assert_array_equal(data['stable_entropy_order'],[[1,2,0]])
        np.testing.assert_allclose(data['host_float64_prefix_before'],[[.2,0,.1]])
        np.testing.assert_array_equal(data['accepted'],event['accepted'])
    def test_post_collection_compiler_inspection_records_text_without_sampling(self):
        engine=fixtures.DebuggerTests().engine();engine.until(2);before=engine.state
        with tempfile.TemporaryDirectory() as d:
            result=capture_compilation(engine,Path(d)/'compiler')
            self.assertEqual(result['status'],'captured',result)
            self.assertTrue((Path(d)/'compiler/stablehlo.txt.gz').is_file())
            self.assertIn('not establish executed binary',result['caveat'])
        self.assertIs(engine.state,before)
    def test_frozen_scope_rejects_new_positions_or_processes(self):
        config=json.loads(Path('configs/direction2_first_step.json').read_text());check_early_config(config)
        with self.assertRaises(ValueError):check_early_config({**config,'capture_positions':[19,42,43]})
        with self.assertRaises(ValueError):check_early_config({**config,'processes':4})
    def test_missing_freeze_returns_nonzero_and_persists_failure(self):
        with tempfile.TemporaryDirectory() as d:
            args=argparse.Namespace(output=Path(d)/'worker',index=1,freeze=Path(d)/'missing')
            self.assertEqual(worker(args),1)
            self.assertEqual(json.loads((args.output/'worker.json').read_text())['status'],'failed')
            with self.assertRaises(FileExistsError):worker(args)
    def test_loading_failure_propagates_and_never_starts_workers(self):
        config=json.loads(Path('configs/direction2_first_step.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            args=argparse.Namespace(output=Path(d)/'run',freeze=Path(d)/'freeze')
            child=MagicMock();child.pid=123;child.wait.return_value=7
            with patch('exp_code.positional_intervention.run_early_repro.verify_frozen',return_value=({'source_sha256':'test'},config)), \
                 patch('exp_code.positional_intervention.run_early_repro.scheduler',return_value={'end_epoch':time.time()+7200}), \
                 patch('exp_code.positional_intervention.run_early_repro.subprocess.Popen',return_value=child) as popen:
                self.assertEqual(supervise(args),7);self.assertEqual(popen.call_count,1)
            record=json.loads((args.output/'supervisor.json').read_text())
            self.assertEqual(record['status'],'failed');self.assertEqual(record['processes'][0]['name'],'loading')
    def test_analysis_localizes_prefill_change_and_equal_weight_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a';a.mkdir();engine,initial=self.engine_and_native(a);self.early(engine,initial,a)
            (a/'weights').mkdir();(a/'weights/identity.json').write_text(json.dumps(tree_hash({'a':np.ones(2)})))
            (a/'case.json').write_text('{}');(a/'compilation_settings.json').write_text('{}')
            (a/'compiler').mkdir();(a/'compiler/compilation.json').write_text('{}')
            b=root/'b';shutil.copytree(a,b)
            equal=compare_early(a,b,root/'equal',make_plots=False)
            self.assertEqual(equal['earliest_saved_divergence'],'none_in_saved_early_states')
            path=b/'early/instrumented/step_0/identity.json';identity=json.loads(path.read_text())
            identity['cache']={'changed':True};path.write_text(json.dumps(identity))
            changed=compare_early(a,b,root/'changed',make_plots=True)
            self.assertEqual(changed['earliest_saved_divergence'],'post_prefill')
            self.assertFalse(changed['weight_differences'])
            self.assertTrue((root/'changed/first_steps.png').is_file())
    def test_report_cannot_claim_complete_for_missing_workers(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);freeze=root/'freeze.json';freeze.write_text(json.dumps({'source_sha256':'test'}))
            result=analyze(root/'missing_run',freeze,root/'analysis',1)
            self.assertEqual(result['status'],'incomplete_or_failed');self.assertEqual(result['primary_validated'],0)
            self.assertTrue((root/'analysis/REPORT.md').is_file())

if __name__=='__main__':unittest.main()
