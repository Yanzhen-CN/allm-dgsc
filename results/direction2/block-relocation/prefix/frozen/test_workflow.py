"""CPU tests for the run registration, failure gates, and duplicate detection."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import workflow as w
from exp_code.positional_intervention.analyze import read_json, sha256, write_json


class WorkflowTests(unittest.TestCase):
    def test_duplicate_filter_ignores_unrelated_jobs(self):
        rows = '99|training|RUNNING\n100|direction2-prefix|PENDING\n101|d2-constructs|RUNNING\n'
        self.assertEqual(w.matching_queue(rows), rows.splitlines()[1:])
        self.assertEqual(w.matching_queue(''), [])

    def test_only_known_legacy_error_can_pass_with_a_nonzero_exit(self):
        passed = dict(status='passed', verified_batch_members=4)
        failed = dict(status='failed', error='CUDA_ERROR_INVALID_VALUE memset jit_unstack')
        self.assertTrue(w.decode_passed('host', 0, passed))
        self.assertTrue(w.decode_passed('legacy', 1, failed))
        self.assertFalse(w.decode_passed('host', 1, failed))
        self.assertFalse(w.decode_passed('legacy', 1, dict(status='failed',error='out of memory')))
        self.assertFalse(w.decode_passed('host', 0, dict(status='passed', verified_batch_members=3)))

    def test_registration_preserves_all_scientific_inputs_and_uses_allocation_deadline(self):
        sources = w.STUDY
        p = w.policy()
        with tempfile.TemporaryDirectory(dir=sources) as temp:
            study = Path(temp)
            run = study/'job-test'
            run.mkdir()
            write_json(study/'freeze.json', {'test':True})
            frozen = dict(files={name:sha256(sources/name) for name in w.CODE}, tests={'cpu':1},
                          protocol_sha256=sha256(sources/'protocol.json'),git_head='cpu-test')
            end = int(time.time()+7200)
            with patch.object(w,'STUDY',study):
                reg, execution = w.build_registration(run,end,'test',frozen)
            self.assertEqual(w.datetime.fromisoformat(execution['gpu_deadline']).timestamp(),end)
            self.assertEqual(sha256(reg/'design.json'),p['reference_hashes']['design.json'])
            launch = read_json(reg/'launch_freeze.json')
            collection = read_json(reg/'collection_freeze.json')
            self.assertEqual(launch['execution_sha256'],sha256(reg/'execution.json'))
            self.assertEqual(collection['launch_freeze_sha256'],sha256(reg/'launch_freeze.json'))
            self.assertEqual(collection['protocol_sha256'],frozen['protocol_sha256'])
            self.assertEqual(execution['placement']['minimum_total_mib'],80000)
            self.assertEqual(execution['placement']['model'],'NVIDIA H100 PCIe')
            self.assertEqual(execution['reference_tokens'],read_json(w.ROOT/p['parent']/'execution.json')['reference_tokens'])
            with self.assertRaises(FileExistsError):
                w.build_registration(run,end,'test',frozen)

    def test_cpu_gate_requires_a_successful_run(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp)/'test.log'
            log.write_text('Ran 2 tests in 1.1s\n\nOK\n')
            self.assertEqual(w.successful_tests(log), 2)
            log.write_text('Ran 2 tests in 1.1s\n\nFAILED\n')
            with self.assertRaises(ValueError):
                w.successful_tests(log)


if __name__=='__main__':
    unittest.main()
