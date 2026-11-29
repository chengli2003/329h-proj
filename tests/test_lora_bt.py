"""Offline tiny-model checks, skipped when optional LoRA packages are absent."""
import importlib.util
from pathlib import Path
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
AVAILABLE = all(importlib.util.find_spec(n) for n in ('torch', 'peft', 'transformers'))


@unittest.skipUnless(AVAILABLE, 'Install requirements-lora.txt to run LoRA checks')
class TestLoRA(unittest.TestCase):
    def test_ordinal_probabilities_and_extreme_margin_gradients(self):
        import torch
        from train_lora_bt import ordinal_log_probs, ordinal_metrics

        margins = torch.tensor([-1e4, -2., 0., 2., 1e4], requires_grad=True)
        gaps = torch.tensor([.5, 1.], requires_grad=True)
        log_probs = ordinal_log_probs(margins, gaps)
        probs = log_probs.exp()
        torch.testing.assert_close(probs.sum(dim=1), torch.ones_like(margins))
        torch.testing.assert_close(probs, probs.flip((0, 1)))
        torch.testing.assert_close(probs[:, 3:].sum(dim=1), margins.sigmoid())
        loss = -log_probs[:, 2].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(margins.grad).all())
        self.assertTrue(torch.isfinite(gaps.grad).all())

        rows = [{'preference_strength': strength} for strength in (-3, 3)]
        scores = ordinal_metrics([10., 10.], rows, [.5, 1.])
        self.assertEqual(scores['ordinal_confusion_matrix'][0][0], 1)
        self.assertEqual(scores['ordinal_confusion_matrix'][5][5], 1)

    def test_saved_adapter_restores_reward_head(self):
        import torch
        from peft import LoraConfig, TaskType, PeftModel, get_peft_model
        from transformers import Qwen3Config, Qwen3ForSequenceClassification
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                            head_dim=16, num_labels=1, pad_token_id=0)
        base = Qwen3ForSequenceClassification(config)
        original = {n: v.detach().clone() for n, v in base.state_dict().items()}
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=2,
                              target_modules=['q_proj', 'v_proj'], modules_to_save=['score']))
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.add_(.01)
        model.eval()
        inputs = {'input_ids': torch.tensor([[1, 2, 3], [1, 4, 5]])}
        expected = model(**inputs).logits
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder, save_embedding_layers=False)
            reloaded_base = Qwen3ForSequenceClassification(config)
            reloaded_base.load_state_dict(original)
            reloaded = PeftModel.from_pretrained(reloaded_base, folder).eval()
            torch.testing.assert_close(reloaded(**inputs).logits, expected)

    def test_epoch_orders_and_search_selection(self):
        import numpy as np
        from train_lora_bt import epoch_orders
        from run_lora_improvements import best_trial
        first, second = epoch_orders(100, 2)
        np.testing.assert_array_equal(first, epoch_orders(100, 2)[0])
        self.assertFalse(np.array_equal(first, epoch_orders(100, 2, seed=1)[0]))
        self.assertEqual(set(first), set(second))
        self.assertFalse(np.array_equal(first, second))
        a = {'best_validation': {'accuracy': .6, 'nll': .5}, 'test_accuracy': .9}
        b = {'best_validation': {'accuracy': .7, 'nll': .6}, 'test_accuracy': .1}
        self.assertIs(best_trial([a, b]), b)
        self.assertIs(best_trial([b, dict(b)]), b)

    def test_optimizer_and_rng_checkpoint_roundtrip(self):
        import torch
        from train_lora_bt import atomic_torch_save
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        def step():
            optimizer.zero_grad()
            loss = model(torch.nn.functional.dropout(torch.ones(2, 4), p=.5)).square().mean()
            loss.backward()
            optimizer.step()
        step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'last.pt'
            atomic_torch_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                               'rng': torch.get_rng_state()}, path)
            step()
            expected = {n: p.detach().clone() for n, p in model.named_parameters()}
            saved = torch.load(path, weights_only=True)
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['rng'])
            step()
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)

    def test_broad_rank16_includes_mlp_and_attention(self):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import Qwen3Config, Qwen3ForSequenceClassification
        from train_lora_bt import TARGETS
        base = Qwen3ForSequenceClassification(Qwen3Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, num_labels=1, pad_token_id=0))
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=16,
                              target_modules=TARGETS['broad'], modules_to_save=['score']))
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        for target in TARGETS['broad']:
            self.assertTrue(any(target in n and 'lora_' in n for n in names))

    def test_gradients_and_checkpoint_reload(self):
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import Qwen3Config, Qwen3ForSequenceClassification
        from train_lora_bt import pair_margins
        torch.manual_seed(0)
        base = Qwen3ForSequenceClassification(Qwen3Config(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, num_labels=1, pad_token_id=0))
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=2,
                              target_modules=['q_proj', 'v_proj'], modules_to_save=['score']))
        model.eval()
        inputs = {'input_ids': torch.tensor([[1, 2, 3], [1, 4, 5]]),
                  'attention_mask': torch.ones(2, 3, dtype=torch.long)}
        margin = pair_margins(model(**inputs).logits)
        torch.nn.functional.softplus(-margin).mean().backward()
        self.assertTrue(any('lora_' in n and p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters()))
        self.assertTrue(any('score' in n and p.requires_grad and p.grad is not None
                            for n, p in model.named_parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        saved = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.1)
        model.load_state_dict(saved, strict=False)
        torch.testing.assert_close(pair_margins(model(**inputs).logits), margin)
        self.assertEqual(pair_margins(torch.tensor([[3.], [1.], [-1.], [2.]])).tolist(), [2., -3.])
