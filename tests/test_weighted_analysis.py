from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_weighted_bt import paired_cases, describe


class TestPairedAnalysis(unittest.TestCase):
    def test_pair_ids_align_and_ties_count_as_errors(self):
        rows = [dict(pair_id=str(i), prompt_id=str(i), magnitude=i % 3 + 1) for i in range(4)]
        a = {'0': 1., '1': -1., '2': 0., '3': 2.}
        b = {'3': 0., '2': 3., '1': -2., '0': 4.}
        cases = paired_cases(rows, a, b)
        self.assertEqual([c['outcome'] for c in cases], ['both_correct','both_incorrect','fix','break'])
        stats = describe(cases)
        self.assertEqual(stats['fixes'], 1)
        self.assertEqual(stats['breaks'], 1)
        self.assertEqual(stats['bt_accuracy'], .5)
        self.assertEqual(stats['accuracy_delta_pp'], 0.)
        self.assertEqual(stats['bt_ties'], 1)
        self.assertEqual(stats['weighted_ties'], 1)
        with self.assertRaises(ValueError):
            paired_cases(rows, {'0': 1.}, b)

    def test_net_change_matches_accuracy_change(self):
        rows = [dict(pair_id=str(i), prompt_id=str(i), magnitude=1) for i in range(3)]
        stats = describe(paired_cases(rows, dict.fromkeys(('0','1','2'), -1.),
                                     {'0': 1., '1': 1., '2': -1.}))
        self.assertEqual(stats['net_correct'], 2)
        self.assertAlmostEqual(stats['accuracy_delta_pp'], 200/3)
