import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.direction2_constructs_retry import check_placement, resource_request, verify_predecessor
from scripts.direction2_constructs_worker import trace_native_startup


class ConstructPlacementTest(unittest.TestCase):
    placement = dict(node='ins085', count=2, gres_type='A6000', model='NVIDIA RTX A6000',
                     reference_driver='575.57.08', partition='burst', qos='burst')

    def test_unallocated_deadline_predecessor(self):
        row = '14241205|DEADLINE|1:0|None|0|None assigned|'
        verify_predecessor(row, '14241205', 'DEADLINE')
        for column, value in ((0,'10'), (1,'PENDING'), (3,'2026-12-03T14:12:00'),
                              (4,'1'), (5,'ins048'), (6,'gres/gpu=1')):
            fields = row.split('|')
            fields[column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                verify_predecessor('|'.join(fields), '14241205', 'DEADLINE')
        with self.assertRaises(ValueError):
            verify_predecessor(row+'\n'+row, '14241205', 'DEADLINE')

    def test_failed_predecessor_keeps_original_policy(self):
        row = '11|FAILED|1:0|2026-12-03T13:01:00|2866|ins085|gres/gpu=2'
        verify_predecessor(row, '11', 'FAILED')
        with self.assertRaises(ValueError):
            verify_predecessor(row, '11', 'DEADLINE')

    def test_submission_pins_node_and_typed_pair(self):
        args = resource_request({'placement': self.placement}, 2)
        self.assertEqual(args, ['--nodelist=ins085', '--gres=gpu:A6000:2', '--partition=burst', '--qos=burst'])
        with self.assertRaises(ValueError):
            resource_request({'placement': self.placement}, 1)
        self.assertEqual(resource_request({}, 2), ['--gres=gpu:2', '--constraint=A6000|l40s'])

    def test_assignment_uses_visible_gpus_and_records_driver(self):
        pair = [dict(uuid=str(i), name='NVIDIA RTX A6000', driver_version='575.57.08', **{'memory.free': '48536'})
                for i in range(2)]
        record = check_placement(self.placement, 'ins085', pair)
        self.assertTrue(record['driver_matches_reference'])
        self.assertEqual(record['gpus'], pair)
        updated = [dict(g, driver_version='different') for g in pair]
        self.assertFalse(check_placement(self.placement, 'ins085', updated)['driver_matches_reference'])
        for node, gpus in [('ins084', pair), ('ins085', pair[:1]), ('ins085', [pair[0]] * 2),
                           ('ins085', [dict(g, name='NVIDIA L40S') for g in pair])]:
            with self.subTest(node=node, gpus=gpus), self.assertRaises(ValueError):
                check_placement(self.placement, node, gpus)

    def test_single_h100_capacity_and_unpinned_assignment(self):
        placement = dict(count=1, gres_type='h100', model='NVIDIA H100 PCIe', minimum_total_mib=80000,
                         reference_driver='550.54.14', partition='burst', qos='burst', cpus=16, memory='72G')
        args = resource_request({'placement': placement}, 1)
        self.assertEqual(args, ['--gres=gpu:h100:1', '--partition=burst', '--qos=burst',
                                '--cpus-per-task=16', '--mem=72G'])
        gpu = dict(name=placement['model'], uuid='a', driver_version='550.54.14', **{'memory.total': '81559'})
        self.assertTrue(check_placement(placement, 'ins050', [gpu])['driver_matches_reference'])
        with self.assertRaises(ValueError):
            check_placement(placement, 'ins048', [dict(gpu, **{'memory.total': '40536'})])

    def test_startup_diagnostics_cancel_on_native_error(self):
        with TemporaryDirectory() as tmp, patch('faulthandler.dump_traceback_later') as start, \
                patch('faulthandler.cancel_dump_traceback_later') as cancel:
            with self.assertRaisesRegex(RuntimeError, 'original'):
                with trace_native_startup(Path(tmp), 120):
                    raise RuntimeError('original')
            start.assert_called_once()
            cancel.assert_called_once()
            self.assertIn('exited', (Path(tmp)/'native_startup_stacks.log').read_text())
