import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_objective_comparison import configurations, build_command, curve_diagnostic, aggregate


def report(late_accuracy=.7, late_loss=.7):
    return {'epochs': 20, 'validation_history': [
        {'step': i * 32, 'fractional_epoch': e,
         'validation': {'accuracy': a, 'nll': loss, 'objective_loss': loss, 'pairs': 352}}
        for i, (e, a, loss) in enumerate([(5, .65, .8), (10, .75, .6), (15, .7, .7),
                                         (18, late_accuracy, late_loss), (20, .69, .8)], 1)]}


class TestComparison(unittest.TestCase):
    def test_full_grid_and_commands_preserve_protocol(self):
        grid = configurations(500) + configurations(4000)
        self.assertEqual(len(grid), 12)
        self.assertEqual(len({tuple(c.values()) for c in grid}), 12)
        self.assertEqual({c['learning_rate'] for c in grid}, {3e-4})
        with tempfile.TemporaryDirectory() as temporary:
            for config in grid:
                command = build_command(config, 20, Path(temporary))
                def value(flag):
                    return command[command.index(flag)+1]
                self.assertEqual(value('--max-length'), '2048')
                self.assertEqual(value('--rank'), '8')
                self.assertEqual(value('--accumulation'), '16')
                self.assertEqual(value('--truncation-policy'), 'preserve-response')
                self.assertIn('--validation-only', command)
                self.assertEqual('--alpha' in command, config['objective'] == 'weighted-bt')
                self.assertEqual(value('--eval-steps'), '16' if config['budget'] == 500 else '50')

    def test_curve_extension_requires_late_improvement(self):
        self.assertFalse(curve_diagnostic(report())['late_learning_signal'])
        self.assertTrue(curve_diagnostic(report(late_accuracy=.76))['late_learning_signal'])
        self.assertTrue(curve_diagnostic(report(late_loss=.59))['late_learning_signal'])
        self.assertEqual(curve_diagnostic(report())['selected_epoch'], 10)

    def test_fixed_lr_summary_requires_both_seeds(self):
        trials = []
        for lr, accuracies in [(3e-4, [.8, .6])]:
            for seed, acc in enumerate(accuracies):
                trials.append({'budget': 500, 'objective': 'bt', 'learning_rate': lr, 'seed': seed,
                               'diagnostic': {'selected_validation': {'accuracy': acc, 'nll': 1-acc},
                                              'selected_epoch': 5}})
        comparison = aggregate(trials)[0]
        self.assertEqual(comparison['fixed_learning_rate'], 3e-4)
        self.assertAlmostEqual(comparison['learning_rates'][0]['mean_validation_accuracy'], .7)
        self.assertIsNone(comparison['preferred_learning_rate'])
        self.assertEqual(aggregate(trials[:1]), [])

    def test_extension_resume_does_not_change_any_other_settings(self):
        from train_lora_bt import check_resume_fingerprint
        original = {'settings': {'epochs': 20, 'seed': 0}, 'subset': 'original'}
        extended = copy.deepcopy(original)
        extended['settings']['epochs'] = 40
        check_resume_fingerprint(original, extended, True)
        check_resume_fingerprint(extended, extended, True)
        with self.assertRaises(ValueError):
            check_resume_fingerprint(original, extended)
        with self.assertRaises(ValueError):
            check_resume_fingerprint(extended, original, True)
        check_resume_fingerprint(extended, original, revise_epochs=True)
        revised_seed = copy.deepcopy(original)
        revised_seed['settings']['seed'] = 1
        with self.assertRaises(ValueError):
            check_resume_fingerprint(extended, revised_seed, revise_epochs=True)
        extended['settings']['seed'] = 1
        with self.assertRaises(ValueError):
            check_resume_fingerprint(original, extended, True)

    def test_weighting_and_microbatch_accumulation_match_full_batch(self):
        import torch
        import torch.nn.functional as F
        from train_lora_bt import objective_loss
        magnitudes = torch.tensor([1, 2, 3])
        weights = magnitudes.float() / magnitudes.float().mean()
        margins = torch.tensor([-.3, .5, 1.2], requires_grad=True)
        expected = (F.softplus(-margins) * weights).mean()
        actual = objective_loss(margins, magnitudes, 'weighted-bt', weights=weights)
        torch.testing.assert_close(actual, expected)
        full_grad, = torch.autograd.grad(actual, margins)
        accumulated = sum(objective_loss(margins[start:end], magnitudes[start:end], 'weighted-bt',
                                        weights=weights[start:end]) * (end-start) / 3
                          for start, end in ((0, 2), (2, 3)))
        accumulated_grad, = torch.autograd.grad(accumulated, margins)
        torch.testing.assert_close(accumulated_grad, full_grad)
        bt = objective_loss(margins, magnitudes, 'bt')
        alpha_zero = objective_loss(margins, magnitudes, 'weighted-bt', weights=torch.ones(3))
        torch.testing.assert_close(bt, alpha_zero)
        raw_gaps = torch.zeros(2, requires_grad=True)
        ordinal = objective_loss(margins, magnitudes, 'ordinal', raw_gaps=raw_gaps)
        ordinal.backward()
        self.assertTrue(torch.isfinite(raw_gaps.grad).all())
        self.assertGreater(raw_gaps.grad.abs().sum().item(), 0)
