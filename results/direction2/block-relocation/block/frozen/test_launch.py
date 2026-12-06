from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_sc as runner
from exp_code.positional_intervention.analyze import read_json,sha256,write_json


class LaunchTests(unittest.TestCase):
    def test_serial_dependency_while_prior_active(self):
        for state in ('PENDING','RUNNING'):
            active='14271922|direction2-prefix|'+state+'\n1|unrelated|RUNNING'
            accounting='14271922|direction2-prefix|'+state+'|0:0'
            self.assertEqual(runner.dependency(active,accounting),
                             ['--dependency=afterok:14271922','--kill-on-invalid-dep=yes'])
        self.assertEqual(runner.dependency('','14271922|direction2-prefix|COMPLETED|0:0'),[])

    def test_duplicate_and_failed_or_unverified_predecessor_block_submission(self):
        ac='14271922|direction2-prefix|PENDING|0:0'
        for other in ('12345678|direction2-block-sc|RUNNING','12345679|d2-constructs|PENDING'):
            with self.assertRaises(ValueError):runner.dependency(other,ac)
        for accounting in ('','14271922|other|RUNNING|0:0','14271922|direction2-prefix|PREEMPTED|1:0',
                           '14271922|direction2-prefix|COMPLETED|1:0'):
            with self.assertRaises(ValueError):runner.dependency('',accounting)

    def test_registration_keeps_original_native_sources_and_sc_protocol(self):
        inputs=runner.STUDY
        files={n:sha256(inputs/n) for n in runner.FILES}
        f=dict(git_head='example',tests={'cpu':1},plan_sha256=files['protocol.json'],files=files)
        with tempfile.TemporaryDirectory(dir=inputs) as tmp:
            study=Path(tmp);folder=study/'job-test';folder.mkdir();write_json(study/'freeze.json',{'test':True})
            with patch.object(runner,'STUDY',study):
                reg,ex=runner.registration(folder,1234567,f)
            self.assertEqual(runner.datetime.fromisoformat(ex['gpu_deadline']).timestamp(),1234567)
            self.assertEqual(ex['placement']['minimum_total_mib'],80000)
            launch=read_json(reg/'launch_freeze.json');col=read_json(reg/'collection_freeze.json')
            self.assertEqual(sha256(reg/'design.json'),runner.p['reference_hashes'][runner.p['parent']+'/design.json'])
            self.assertEqual(sha256(reg/'launch_freeze.json'),col['launch_freeze_sha256'])
            self.assertEqual(sha256(reg/'execution.json'),launch['execution_sha256'])
            self.assertEqual(col['protocol_sha256'],f['plan_sha256'])
            self.assertTrue(any(k.endswith('/collect_sc.py') for k in col['sources']))
            with self.assertRaises(FileExistsError):runner.registration(folder,1234567,f)


if __name__=='__main__':
    unittest.main()
