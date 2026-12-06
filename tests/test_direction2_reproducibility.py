"""Native tiny-model and failure checks for the baseline-only diagnostic."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import test_canvas_debugger as fixtures
from exp_code.positional_intervention.repro_controls import run_controls
from exp_code.positional_intervention.batch_gates import save_events
from exp_code.positional_intervention.analyze_reproducibility import compare_event_files,validate_worker_artifacts
from exp_code.positional_intervention.analyze import sha256
from exp_code.positional_intervention.run_reproducibility import worker,remaining,check_config,validate_loading_reference
from exp_code.positional_intervention.report_reproducibility import report_run,main as report_main

class Tokenizer:
    def decode(self,ids):return str(np.asarray(ids).tolist())

class ReproducibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixtures.DebuggerTests.setUpClass()
    def engine(self):
        engine=fixtures.DebuggerTests().engine();initial=engine.state;engine.until(1)
        return engine,initial
    def run_controls(self,engine,initial,output,**kwargs):
        return run_controls(engine,initial,output=output,tokenizer=Tokenizer(),case_id='tiny:1',seed=11,
            focus=0,source=0,target=1,tokens=[0,1],horizon=kwargs.pop('horizon',5),**kwargs)
    def test_four_controls_native_prefix_and_real_stop_horizon(self):
        engine,initial=self.engine();base=engine.state;engine.save('user')
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);engine.run();save_events(d/'native.npz',engine.recorder.events);engine.restore('user')
            result=self.run_controls(engine,initial,d/'controls',native_events=d/'native.npz')
            self.assertEqual(result['status'],'passed');self.assertTrue(all(result['checks'].values()))
            self.assertEqual(len(result['branches']),4)
            for branch in result['branches'].values():
                self.assertEqual(branch['observed_followups'],3);self.assertEqual(branch['stop_reason'],'step_cap')
            fingerprints=json.loads((d/'controls/instrumented/fingerprints.json').read_text())
            self.assertEqual([f['step'] for f in fingerprints],[1,2,3,4])
        self.assertIs(engine.state,base);self.assertEqual(list(engine.snapshots),['user'])
    def test_horizon_is_not_a_native_step_cap_and_noop_dose_is_saved(self):
        engine,initial=self.engine()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);r=self.run_controls(engine,initial,d/'controls',horizon=1)
            for name in r['branches']:
                branch=json.loads((d/'controls'/name/'branch.json').read_text())
                self.assertEqual(branch['stop_reason'],'probe_horizon')
                self.assertEqual(json.loads(branch['stop_reasons']),['probe_horizon'])
                self.assertFalse(branch['focus_stopped']);self.assertEqual(branch['observed_followups'],1)
            edit=r['branches']['noop']['edit']
            self.assertTrue(edit['exact_noop']);self.assertEqual(edit['actual_source_loss'],0)
            self.assertEqual(edit['actual_destination_gain'],0)
    def test_full_event_comparison_includes_native_schedule(self):
        engine,initial=self.engine()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);save_events(d/'a.npz',engine.recorder.events)
            with np.load(d/'a.npz') as z:values={k:z[k] for k in z.files}
            values['target']=values['target'].copy();values['target'][0,0]+=.01
            np.savez_compressed(d/'b.npz',**values)
            comparison=compare_event_files(d/'a.npz',d/'b.npz',require_full=True)
            self.assertFalse(comparison['equal']);self.assertEqual(comparison['first_difference']['field'],'target')
    def test_failure_restores_state_rng_cache_and_preserves_diagnostics(self):
        engine,initial=self.engine();base=engine.state;cache=engine.cache
        with tempfile.TemporaryDirectory() as d:
            with patch.object(engine,'step',side_effect=RuntimeError('injected failure')):
                with self.assertRaisesRegex(RuntimeError,'injected failure'):self.run_controls(engine,initial,Path(d)/'controls')
            r=json.loads((Path(d)/'controls/controls.json').read_text())
            self.assertEqual(r['status'],'failed');self.assertTrue(r['restored_state'] and r['restored_cache'] and r['restored_trace'])
        self.assertIs(engine.state,base);self.assertIs(engine.cache,cache);self.assertFalse(engine.snapshots)
    def test_native_mismatch_stops_after_first_control(self):
        engine,initial=self.engine();engine.save('user');base=engine.state
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);engine.run();save_events(d/'native.npz',engine.recorder.events);engine.restore('user')
            with np.load(d/'native.npz') as z:data={k:z[k] for k in z.files}
            data['accepted'][1,0,0]=~data['accepted'][1,0,0];np.savez_compressed(d/'native.npz',**data)
            with self.assertRaisesRegex(AssertionError,'Diagnostic control failed'):
                self.run_controls(engine,initial,d/'controls',native_events=d/'native.npz')
            r=json.loads((d/'controls/controls.json').read_text())
            self.assertFalse(r['checks']['actual_probe_baseline_matches_native']);self.assertEqual(list(r['branches']),['baseline'])
        self.assertIs(engine.state,base)
    def test_order_comparison_ignores_only_row_order(self):
        engine,initial=self.engine()
        with tempfile.TemporaryDirectory() as d:
            r=self.run_controls(engine,initial,Path(d)/'controls',mode='order')
            self.assertEqual(r['status'],'passed')
            comparison=json.loads((Path(d)/'controls/order_b/reference_comparison.json').read_text())
            self.assertTrue(comparison['keyed_observations_equal']);self.assertTrue(comparison['equal'])
    def test_missing_step_is_not_censoring(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.npz';b=Path(d)/'b.npz'
            np.savez(a,step=np.array([0,1,2]),after=np.zeros((3,1,2),dtype=int))
            np.savez(b,step=np.array([0,2]),after=np.zeros((2,1,2),dtype=int))
            with self.assertRaisesRegex(ValueError,'Missing'):compare_event_files(a,b)
            np.savez(b,step=np.array([0,1]),after=np.zeros((2,1,2),dtype=int))
            result=compare_event_files(a,b);self.assertTrue(result['equal']);self.assertEqual(result['only_first_steps'],[3])
    def test_worker_failure_returns_nonzero_with_saved_status(self):
        with tempfile.TemporaryDirectory() as d:
            args=argparse.Namespace(output=Path(d)/'worker',mode='primary',index=1,freeze=Path(d)/'missing')
            self.assertEqual(worker(args),1)
            self.assertEqual(json.loads((args.output/'worker.json').read_text())['status'],'failed')
    def test_incomplete_or_tampered_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);artifact=d/'evidence.json';artifact.write_text('{}')
            record=dict(status='passed',artifacts={'evidence.json':sha256(artifact)})
            (d/'worker.json').write_text(json.dumps(record));artifact.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'artifact missing or changed'):validate_worker_artifacts(d)
            artifact.unlink()
            with self.assertRaisesRegex(ValueError,'artifact missing or changed'):validate_worker_artifacts(d)
    def test_admission_uses_earlier_scheduler_or_study_deadline(self):
        config={'collection_deadline_utc':'1970-01-01T00:03:20+00:00'}
        with patch('exp_code.positional_intervention.run_reproducibility.time.time',return_value=100):
            self.assertEqual(remaining(config,{'end_epoch':150}),50)
            self.assertEqual(remaining(config,{'end_epoch':300}),100)
    def test_allocation_clock_starts_with_scheduler_not_submission(self):
        config={'walltime_mode':'allocation','analysis_reserve_seconds':180}
        with patch('exp_code.positional_intervention.run_reproducibility.time.time',return_value=10000):
            self.assertEqual(remaining(config,{'end_epoch':10200}),20)
        with self.assertRaisesRegex(ValueError,'actual scheduler'):remaining(config)
    def test_queued_config_rejects_old_deadlines_and_invalid_reserve(self):
        root=Path(__file__).resolve().parents[1]
        config=json.loads((root/'configs/direction2_reproducibility_queued.json').read_text())
        check_config(config)
        changed={**config,'collection_deadline_utc':'2000-01-01T00:00:00+00:00'}
        with self.assertRaisesRegex(ValueError,'expired study deadline'):check_config(changed)
        with self.assertRaisesRegex(ValueError,'Invalid analysis'):check_config({**config,'analysis_reserve_seconds':-1})
    def test_loading_reference_blocks_changed_prompts_or_failed_generation(self):
        reference=dict(status='passed',generation_passed=True,hardware={'device_kinds':['NVIDIA H100 PCIe']},checkpoint_identity={'verified':'same'},
            generation={k:k for k in ('case_id','focus','seed','batch','rendered_prompts','max_new_tokens','static_max_out_length','canvas_length','max_denoising_steps')})
        validate_loading_reference(reference,reference)
        changed=copy.deepcopy(reference);changed['generation']['rendered_prompts']='changed'
        with self.assertRaisesRegex(ValueError,'setting changed'):validate_loading_reference(changed,reference)
        changed=copy.deepcopy(reference);changed['generation_passed']=False
        with self.assertRaisesRegex(ValueError,'did not pass'):validate_loading_reference(changed,reference)
    def test_unattended_report_preserves_running_records_as_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);run=d/'run';(run/'process_1').mkdir(parents=True)
            (run/'process_1/worker.json').write_text(json.dumps({'status':'running'}))
            freeze=d/'freeze.json';freeze.write_text(json.dumps({'source_sha256':'test'}))
            result=report_run(run,freeze,d/'analysis',130)
            self.assertEqual(result['status'],'incomplete_or_failed');self.assertEqual(result['primary_validated'],0)
            self.assertEqual(result['processes']['process_1']['status'],'interrupted_or_incomplete')
            self.assertEqual(json.loads((run/'process_1/worker.json').read_text())['status'],'running')
            self.assertTrue((d/'analysis/REPORT.md').is_file())
    def test_unattended_report_returns_nonzero_for_unverified_pass_record(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);run=d/'run';(run/'process_1').mkdir(parents=True)
            (run/'process_1/worker.json').write_text(json.dumps({'status':'passed'}))
            freeze=d/'freeze.json';freeze.write_text(json.dumps({'source_sha256':'test'}))
            with patch('sys.argv',['report','--run',str(run),'--freeze',str(freeze),'--output',str(d/'analysis'),'--collection-exit-code','1']):
                self.assertEqual(report_main(),1)
            result=json.loads((d/'analysis/summary.json').read_text())
            self.assertEqual(result['processes']['process_1']['status'],'validation_failed')
            self.assertEqual(result['primary_validated'],0)

if __name__=='__main__':unittest.main()
