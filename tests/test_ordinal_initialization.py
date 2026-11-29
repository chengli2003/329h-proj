from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class TestFrequencyInitialization(unittest.TestCase):
    def test_zero_margin_probabilities_match_training_frequencies(self):
        import torch
        from train_lora_bt import frequency_ordinal_initialization, ordinal_log_probs
        magnitudes = [1]*206 + [2]*175 + [3]*119
        state = torch.get_rng_state()
        init = frequency_ordinal_initialization(magnitudes)
        torch.testing.assert_close(state, torch.get_rng_state())
        self.assertEqual(init['pseudocount_per_category'], 0.)
        self.assertAlmostEqual(init['initial_gaps'][0], .8760354701545602)
        probabilities = ordinal_log_probs(torch.zeros(1, dtype=torch.float64),
                                         torch.tensor(init['initial_gaps'], dtype=torch.float64)).exp()[0]
        target = torch.tensor([119, 175, 206, 206, 175, 119], dtype=torch.float64)/1000
        torch.testing.assert_close(probabilities, target)
        gaps = torch.tensor(init['initial_gaps'])
        adjusted = gaps - 1e-4
        raw = adjusted + torch.log(-torch.expm1(-adjusted))
        torch.testing.assert_close(torch.nn.functional.softplus(raw)+1e-4, gaps)

    def test_missing_categories_are_smoothed_and_invalid_data_rejected(self):
        import torch
        from train_lora_bt import frequency_ordinal_initialization, ordinal_log_probs
        init = frequency_ordinal_initialization([1]*10)
        self.assertEqual(init['pseudocount_per_category'], .5)
        p = ordinal_log_probs(torch.zeros(1), torch.tensor(init['initial_gaps'])).exp()
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue((p > 0).all())
        for invalid in ([], [0], [4], [-1]):
            with self.assertRaises(ValueError):
                frequency_ordinal_initialization(invalid)
