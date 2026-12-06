"""Hardware migration cannot bypass native validation or widen the pilot."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from exp_code.positional_intervention import hardware_recovery as hardware
from exp_code.positional_intervention import recover_batch as recovery


class HardwareRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.report_path = self.root/'loading_validation.json'
        self.reference_path = self.root/'reference.json'
        self.sources = {'native_sampler.py': 'unchanged'}
        self.old = {'collection_identity_sha256': 'prior'}
        self.items = {k: {'status': 'complete'} for k in
                      ('t2_quote_half','t2_return_half','t4_return_half')}
        self.items['t4_quote_half'] = {'status': 'skipped'}
        self.items.update({k: {'status': 'pending'} for k in hardware.ITEMS})
        self.policy = dict(schema=1, prior_collection_identity_sha256='prior',
            recovery_items=list(hardware.ITEMS), target_gpu_name_pattern=r'^NVIDIA H100(?: |$)',
            minimum_gpu_mib=75000, source_sha256=hardware.source_digest(self.sources))
        batch = ['mbpp:133','mbpp:464','mbpp:277','mbpp:59']
        self.base = dict(design_file_sha256='frozen', source_files=self.sources,
            python='same', executable='same', dependencies={}, flags={}, module_origins={},
            design=dict(case_id='mbpp:277', expected_focus=2, expected_seed=100008,
                        expected_batch=batch, canvas_length=256, max_denoising_steps=48))
        self.previous = dict(gpu=[dict(name='NVIDIA RTX PRO 6000 Blackwell Server Edition',
                driver='575.57.08', memory='97887 MiB')], checkpoint={'sha256':'fixed'},
                effective_jax_config={'precision':'unchanged'})
        g = dict(case_id='mbpp:277', focus=2, seed=100008, batch=[{'id':s} for s in batch],
                 rendered_prompts=['prompt '+s for s in batch], max_new_tokens=256,
                 static_max_out_length=1024, canvas_length=256, max_denoising_steps=48)
        self.report = dict(status='passed', load_passed=True, generation_passed=True,
            hardware=dict(allocation={'job_id':'123'}, default_backend='gpu', devices=['cuda:0'],
                cpu_devices=['cpu:0'], nvidia_smi='NVIDIA H100 PCIe, GPU-test, 575.57.08, 81559 MiB',
                effective_jax_config=self.previous['effective_jax_config']),
            config_sha256='frozen', environment={k:self.base[k] for k in
                ('python','executable','dependencies','flags','module_origins')},
            checkpoint_identity=self.previous['checkpoint'], physical_memory_bytes=81559*2**20,
            weight_memory=dict(total_restore_bytes=51647857308, retained_text_bytes=50501973564),
            memory_before_restore={'bytes_limit':75*2**30}, actual_parameter_dtypes=['bfloat16'],
            actual_parameter_bytes=50501973564, weight_load_attempts=1, parameter_arrays=600,
            unique_parameter_array_objects=600, generation=g, assigned_gpu_memory='recorded',
            memory_after_generation={'peak_bytes_in_use':64*2**30})
        self.reference_path.write_text(json.dumps(dict(status='passed',
            checkpoint_identity=self.previous['checkpoint'], generation=g)))
        np.save(self.root/'native_tokens.npy', np.ones((4,256), dtype=np.int32))
        (self.root/'decoded_canvas.json').write_text(json.dumps({s:'code' for s in batch}))

    def validate(self, report=None):
        self.report_path.write_text(json.dumps(self.report if report is None else report))
        return hardware.validate_loading(self.policy, self.old, self.previous, self.base,
            self.report_path, '123', self.reference_path)

    def test_explicit_migration_retains_strict_scientific_and_default_gpu_checks(self):
        migration = self.validate()
        current = copy.deepcopy(self.previous); current['gpu'] = migration['validated_gpu']
        with self.assertRaises(ValueError): recovery.verify_execution_identity(self.previous,current)
        recovery.verify_execution_identity(self.previous,current,migration)
        for key in ('checkpoint','effective_jax_config','gpu'):
            changed=copy.deepcopy(current);changed[key]={'different':'value'}
            with self.subTest(key=key), self.assertRaises(ValueError):
                recovery.verify_execution_identity(self.previous,changed,migration)

    def test_invalid_loading_generation_hardware_or_precision_blocks_collection(self):
        mutations = [
            ('failed load', lambda r:r.update(load_passed=False)),
            ('failed generation', lambda r:r.update(generation_passed=False)),
            ('foreign job', lambda r:r['hardware']['allocation'].update(job_id='other')),
            ('CPU', lambda r:r['hardware'].update(default_backend='cpu')),
            ('wrong checkpoint', lambda r:r.update(checkpoint_identity={'sha256':'changed'})),
            ('wrong precision', lambda r:r.update(actual_parameter_dtypes=['float16'])),
            ('wrong seed', lambda r:r['generation'].update(seed=1)),
            ('wrong prompt', lambda r:r['generation'].update(rendered_prompts=['different'])),
            ('wrong length', lambda r:r['generation'].update(max_new_tokens=1024)),
            ('allocator cap', lambda r:r.update(memory_before_restore={'bytes_limit':40*2**30})),
            ('insufficient device', lambda r:r.update(physical_memory_bytes=48*2**30)),
            ('foreign GPU', lambda r:r['hardware'].update(nvidia_smi='NVIDIA A100, GPU-test, 575.57.08, 81559 MiB')),
        ]
        for label, mutate in mutations:
            r=copy.deepcopy(self.report);mutate(r)
            with self.subTest(label=label), self.assertRaises(ValueError):self.validate(r)

    def test_missing_native_output_and_changed_recovery_scope_are_rejected(self):
        hardware.validate_plan(self.policy,self.old,self.items,self.sources)
        (self.root/'native_tokens.npy').unlink()
        with self.assertRaises(ValueError):self.validate()
        changed=copy.deepcopy(self.items);changed['t2_quote_half']['status']='pending'
        with self.assertRaises(ValueError):hardware.validate_plan(self.policy,self.old,changed,self.sources)
        with self.assertRaises(ValueError):hardware.validate_plan(self.policy,self.old,self.items,{'native_sampler.py':'changed'})

    def test_loading_process_failure_persists_failure_and_never_starts_recovery(self):
        policy_path=self.root/'policy.json';policy_path.write_text(json.dumps(self.policy))
        output=self.root/'attempt'
        prepared=(self.old,self.items,[],self.base['design'],{},self.base)
        with mock.patch.object(recovery,'prepare_recovery',return_value=prepared), \
             mock.patch.object(recovery,'main') as recover, \
             mock.patch.object(hardware,'command',return_value='allocation'), \
             mock.patch.object(hardware.subprocess,'Popen') as process:
            process.return_value.wait.return_value=1;process.return_value.pid=999
            with self.assertRaisesRegex(ValueError,'Loading/native generation failed'):
                hardware.main(['--prior',str(self.root),'--output',str(output),'--policy',str(policy_path)])
            recover.assert_not_called()
        status=json.loads((output/'workflow_status.json').read_text())
        self.assertEqual(status['stage'],'failed');self.assertEqual(status['exit_code'],1)


if __name__=='__main__':unittest.main()
