import unittest
from scripts.review_context_events import segment_readout


class ContextEventReviewTests(unittest.TestCase):
    def test_later_context_cannot_make_an_earlier_interval_look_correct(self):
        rows=[dict(completed_step=str(i),correct=str(i>=8),answer_json='"13"' if i>=8 else '"11"')
              for i in range(1,11)]
        result=segment_readout(rows,5,7)
        self.assertIsNone(result['first_observed_stable_correct_step'])
        self.assertEqual(result['last_answer_json'],'"11"')
        self.assertEqual(segment_readout(rows,7,10)['first_observed_stable_correct_step'],8)

    def test_transient_success_and_unobserved_intervals_are_not_stable_repair(self):
        rows=[dict(completed_step=str(i),correct=str(i in (6,8,9)),answer_json='null') for i in range(6,10)]
        self.assertEqual(segment_readout(rows,5,9)['first_observed_stable_correct_step'],8)
        self.assertIsNone(segment_readout(rows,9,12)['last_correct'])


if __name__=='__main__':unittest.main()
