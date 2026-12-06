import unittest
from scripts.direction2_constructs_retry_report import terminal_workers


class TerminalWorkersTest(unittest.TestCase):
    def test_timeout_preserves_the_last_recorded_stage(self):
        workers = {'1': {'status': 'starting'}, '2': {'status': 'unstarted'}}
        recovery = {'error': 'TimeoutExpired(worker, 2806)', 'stages': {'worker_1': {'started': '13:02'}}}
        self.assertEqual(terminal_workers(workers, 'FAILED', recovery), {'1': 'time_limited', '2': 'unstarted'})
        self.assertEqual(workers['1']['status'], 'starting')

    def test_terminal_scheduler_state_only_changes_the_active_worker(self):
        workers = {'1': {'status': 'complete'}, '2': {'status': 'custom_batch_gate'}}
        recovery = {'stages': {'worker_1': {'finished': '12:05'}, 'worker_2': {'started': '12:06'}}}
        for state, status in [('TIMEOUT','time_limited'), ('PREEMPTED','preempted')]:
            with self.subTest(state=state):
                self.assertEqual(terminal_workers(workers, state, recovery), {'1': 'complete', '2': status})

    def test_completed_and_failed_scientific_outcomes_survive_timeout(self):
        workers = {'1': {'status': 'complete'}, '2': {'status': 'failed'}}
        recovery = {'stages': {'worker_1': {'finished': '12:05'}, 'worker_2': {'started': '12:06'}}}
        self.assertEqual(terminal_workers(workers, 'TIMEOUT', recovery), {'1': 'complete', '2': 'failed'})
