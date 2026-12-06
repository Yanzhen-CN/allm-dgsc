import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from exp_code.positional_intervention import run_paired_quote as runner
from exp_code.positional_intervention.analyze import read_json, write_json
from exp_code.positional_intervention.paired_quote import decision, neighbor_score, translation_scores
from exp_code.positional_intervention.position_math import probabilities


class PairedQuoteTests(unittest.TestCase):
    def setUp(self):
        self.definition = read_json(runner.CONFIG)['primary_measurement']
        generator = np.random.default_rng(4)
        self.templates = {k: generator.random((3, 8)) for k in (-1, 0, 1)}

    def test_exact_both_directions_and_partial_shifts(self):
        for sign in (1, -1):
            for fraction in (.25, 1.):
                edited = (1-fraction)*self.templates[0] + fraction*self.templates[sign]
                score = translation_scores(edited, self.templates, sign, 1e-12)
                self.assertTrue(score['intended_wins'])
                self.assertEqual(score['closest_offset'], sign)
                self.assertAlmostEqual(score['best_fraction_toward_intended'], fraction)
                self.assertAlmostEqual(score['fitted_intended_rmse'], 0)
                opposite = translation_scores(edited, self.templates, -sign, 1e-12)
                self.assertLess(opposite['intended_margin'], 0)

    def test_per_token_offsets_and_flat_patterns_tie(self):
        edited = self.templates[0] + np.array([[.1], [-.01], [.3]])
        self.assertFalse(translation_scores(edited, self.templates, 1, 1e-12)['intended_wins'])
        flat = {k: np.full((3, 8), .2) for k in self.templates}
        score = translation_scores(flat[0], flat, 1, 1e-12)
        self.assertIsNone(score['best_fraction_toward_intended'])
        self.assertIsNone(score['closest_offset'])

    def test_excludes_edited_rows_anchor_and_after_edit(self):
        def observation():
            return dict(phase='next_model_prediction', completed_step=3, records=[
                dict(position=p, token_id=t, probability=((p*t) % 23) / 50, active_at_last_step=True)
                for p in range(36, 50) for t in (12234, 2060, 642, 107)])
        baseline, edited = observation(), observation()
        for row in edited['records']:
            if row['position'] in (42,43) or row['token_id'] == 12234:
                row['probability'] = .99
        score = neighbor_score(baseline, edited, self.definition, 1)
        self.assertEqual(score['rmse_unshifted'], 0)
        self.assertEqual(set(score['tokens']), {'2060', '642', '107'})
        with self.assertRaisesRegex(ValueError, 'support'):
            neighbor_score(baseline, edited, {**self.definition, 'positions': [41]}, 1)
        with self.assertRaisesRegex(ValueError, 'measurement time'):
            neighbor_score(baseline, {**edited, 'phase':'after_edit'}, self.definition, 1)
        for row in edited['records']:
            row['active_at_last_step'] = False
        with self.assertRaisesRegex(ValueError, 'Inactive'):
            neighbor_score(baseline, edited, self.definition, 1)

    def test_decision_counts_eligible_processes_and_requires_two_directions(self):
        def block(f, r):
            return {'status': 'complete', 'directions': {
                name: {'neighbor_score': {'intended_wins': win}} for name,win in [('forward', f), ('reverse', r)]}}
        win, mixed, skip = block(True, True), block(True, False), {'status':'skipped'}
        self.assertEqual(decision([win, skip, win]), 'recurred')
        self.assertEqual(decision([win, win, mixed]), 'mixed_across_processes')
        self.assertEqual(decision([mixed, mixed, skip]), 'did_not_recur')
        self.assertEqual(decision([win, skip, skip]), 'insufficient_eligible_processes')
        self.assertEqual(decision([win, win, {'status':'failed'}]), 'incomplete')

    def test_eligibility_rederived_from_saved_focus_logits_and_done(self):
        with tempfile.TemporaryDirectory() as d:
            gate = Path(d)
            for value, inactive, eligible in [(0, False, False), (9, False, True), (9, True, False)]:
                rows = np.zeros((14, 12235), np.float32)
                rows[[6,7],12234] = value
                p = probabilities(rows[[6,7]])[:,12234]
                np.savez(gate/'prefill_2_watched_rows.npz', sc_logits=rows, canvas=np.zeros((4,256),int),
                         done=np.array([False,False,inactive,False]))
                write_json(gate/'prefill_2_full_identity.json', {'step':2})
                record = dict(eligible=eligible, active=not inactive, finite_anchor_logits=True,
                              canvas_token_ids=[0,0], completed_step=2, requested_step=2, anchor_probabilities=p.tolist(),
                              thresholds={'source_min':.01, 'target_min':.01}, reasons=[] if eligible else ['skip'])
                runner.validate_eligibility(record, gate, 2)
                with self.assertRaisesRegex(ValueError, 'Eligibility'):
                    runner.validate_eligibility({**record, 'eligible':not eligible}, gate, 2)

    def test_loading_or_control_failure_prevents_subsequent_processes(self):
        for failure in ('loading', 'controls'):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                write_json(root/'frozen.json', {})
                def child(run, name, args, seconds):
                    if name == 'loading':
                        if failure == 'loading':
                            raise RuntimeError('loading failed')
                        (run/'loading').mkdir()
                        write_json(run/'loading/loading_validation.json', {})
                with patch.dict(os.environ, {'SLURM_JOB_ID':'12'}), \
                     patch.object(runner, 'verified_freeze', return_value={'config':{'pilot':'pilot.json'}}), \
                     patch.object(runner, 'check_loading', return_value={'hardware':{'nvidia_smi':'gpu'}}), \
                     patch.object(runner, 'ensure_time'), patch.object(runner, 'verify_assigned_gpu'), \
                     patch.object(runner, 'child_process', side_effect=child) as started, \
                     patch.object(runner, 'validate_block', side_effect=ValueError('invalid controls')):
                    self.assertEqual(runner.run_study(root), 1)
                record = read_json(root/'job-12/status.json')
                self.assertEqual(record['stage'], 'failed')
                self.assertEqual(record['primary']['process_2']['status'], 'pending')
                self.assertEqual(record['decision'], 'incomplete')
                self.assertEqual([call.args[1] for call in started.call_args_list],
                                 ['loading'] if failure == 'loading' else ['loading','process_1'])


if __name__ == '__main__':
    unittest.main()
