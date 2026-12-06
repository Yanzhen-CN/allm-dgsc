"""Checks for the unattended replication's wall time, completion and failure reporting."""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import direction3_followup as followup


class Direction3FollowupTests(unittest.TestCase):
    def test_scheduler_end_replaces_only_the_application_timer(self):
        plan = {'runtime_budget': {'seconds': 10800, 'reserve_seconds': 180}, 'max_denoising_steps': 48}
        before = deepcopy(plan)
        now = datetime.now().replace(microsecond=0)
        end = now + timedelta(days=14)
        with patch.dict('os.environ', SLURM_JOB_ID='123'), patch('time.time', return_value=now.timestamp()), \
                patch('subprocess.check_output', return_value=f'JobId=123 EndTime={end.isoformat()}'):
            followup.allocation(plan)
        self.assertEqual(plan['runtime_budget']['seconds'], int(end.timestamp() - now.timestamp()) + 1)
        plan['runtime_budget']['seconds'] = before['runtime_budget']['seconds']
        self.assertEqual(plan, before)

    def test_expiring_allocation_cannot_start_collection(self):
        plan = {'runtime_budget': {'seconds': 10800, 'reserve_seconds': 180}}
        now = datetime.now().replace(microsecond=0)
        with patch.dict('os.environ', SLURM_JOB_ID='123'), patch('time.time', return_value=now.timestamp()), \
                patch('subprocess.check_output', return_value=f'EndTime={now.isoformat()}'), \
                self.assertRaisesRegex(ValueError, 'insufficient time'):
            followup.allocation(plan)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.study = Path(tmp.name)
        self.root = self.study / 'run'
        branch = self.root / 'case-attempt-01' / 'after-3-test'
        branch.mkdir(parents=True)
        self.plan = {'cases': [{'id': 'case', 'update_steps': [3], 'conditions': [{'id': 'test'}]}]}
        followup.save(branch / 'validation.json', {'state_sha256': 'measured'})
        followup.save(self.root / 'execution_status.json', {'status': 'planned_cases_finished', 'pending': []})
        followup.save(self.root / 'queue_state.json', {'blocked': False, 'deferred': False,
                      'pending': {'case': []}, 'outcomes': {'case': 'completed'}})
        self.journal = {'key': {'state_sha256': 'measured',
                        'record': {'branch': str(branch.relative_to(self.root)), 'status': 'complete'}}}
        followup.save(self.root / 'completed_conditions.json', self.journal)
        self.rows = [{'scenario': 'case', 'breakpoint': 3, 'condition': 'test', 'active_correct': False}]
        self.summary = {'distinct_source_prompts': 1}

    def test_incorrect_semantic_result_is_still_a_completed_measurement(self):
        with patch('scripts.review_dynamic_revision.review', return_value=(self.rows, self.summary)):
            followup.audit(self.study, self.plan)
        self.assertIn('False', (self.study / 'branches.csv').read_text())

    def test_duplicate_condition_cannot_fill_missing_plan_entry(self):
        self.plan['cases'][0]['conditions'].append({'id': 'another'})
        with patch('scripts.review_dynamic_revision.review', return_value=(self.rows * 2, self.summary)), \
                self.assertRaisesRegex(ValueError, 'Incomplete registered collection'):
            followup.audit(self.study, self.plan)
        self.assertEqual(json.loads((self.study / 'review.json').read_text()), self.summary)

    def test_validation_state_must_match_the_journal(self):
        self.journal['key']['state_sha256'] = 'other'
        followup.save(self.root / 'completed_conditions.json', self.journal)
        with patch('scripts.review_dynamic_revision.review', return_value=(self.rows, self.summary)), \
                self.assertRaisesRegex(ValueError, 'Invalid branch'):
            followup.audit(self.study, self.plan)


if __name__ == '__main__':
    unittest.main()
