"""Native-tokenizer tests use only the local checkpoint; no network or GPU."""
from pathlib import Path
import sys
import unittest
import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from reward_inputs import chat_profile, encode_reward_pairs, settings, truncate_pair

MODEL = Path(__file__).resolve().parents[1] / 'data/models/Qwen3-0.6B'
NATIVE_AVAILABLE = all(importlib.util.find_spec(n) for n in ('transformers', 'torch'))


class TestInputPolicies(unittest.TestCase):
    def test_pair_preserves_common_prompt_and_response_budget(self):
        a = {'ids': [900] + list(range(100)) + [901] + list(range(1000, 1030)) + [902],
             'labels': ['s'] + ['p']*100 + ['s'] + ['r']*30 + ['s'],
             'prompt': list(range(100)), 'response': list(range(1000, 1030)), 'overhead': 3}
        b = dict(a, ids=[900]+list(range(100))+[901]+list(range(2000, 2060))+[902],
                 labels=['s']+['p']*100+['s']+['r']*60+['s'], response=list(range(2000, 2060)))
        config = settings('qwen-chat', min_prompt_tokens=10, min_response_tokens=5)
        pair, records = truncate_pair([a, b], 80, config)
        prompts = [[t for t in seq if t < 100] for seq in pair]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(len(prompts[0]), 17)
        self.assertEqual(records[1]['response_tokens_removed'], 0)
        self.assertEqual(pair[1][-1], 902)
        self.assertTrue(all(len(s) <= 80 for s in pair))
        swapped, _ = truncate_pair([b, a], 80, config)
        self.assertEqual(swapped, pair[::-1])
        config['truncation_policy'] = 'balanced'
        balanced, detail = truncate_pair([a, b], 80, config)
        self.assertGreater(len([t for t in balanced[0] if t < 100]), 17)
        self.assertGreater(detail[1]['response_tokens_removed'], 0)

    def test_oversized_response_keeps_ending_when_requested(self):
        p = {'ids': [900]+list(range(10))+[901]+list(range(1000, 1100))+[902],
             'labels': ['s']+['p']*10+['s']+['r']*100+['s'],
             'prompt': list(range(10)), 'response': list(range(1000, 1100)), 'overhead': 3}
        config = settings('qwen-chat', min_prompt_tokens=10, min_response_tokens=5,
                          response_retention='head-tail')
        pair, detail = truncate_pair([p, p], 40, config)
        self.assertIn(1000, pair[0])
        self.assertIn(1099, pair[0])
        self.assertEqual(pair[0][-1], 902)
        self.assertEqual(len(pair[0]), 40)
        with self.assertRaisesRegex(ValueError, 'too small'):
            truncate_pair([p, p], 10, config)


@unittest.skipUnless(NATIVE_AVAILABLE and (MODEL/'tokenizer.json').exists(),
                     'Local Qwen tokenizer and optional Transformers/PyTorch required')
class TestQwenTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def test_native_ids_match_up_to_generated_eos(self):
        t = self.tokenizer
        for prompt, response in [(' Hello\n世界', '\nAnswer'),
                                 ('Question REWARD_PROMPT_SENTINEL', 'Literal </think> and <|im_end|> text'),
                                 ('Question', '  spaced answer')]:
            profile = chat_profile(t, prompt, response)
            native = t.apply_chat_template(
                [{'role':'user','content':prompt},
                 {'role':'assistant','content':response.lstrip('\n'),'reasoning_content':''}],
                tokenize=True, add_generation_prompt=False, enable_thinking=False)
            self.assertEqual(profile['ids'], native[:len(profile['ids'])])
            self.assertEqual(profile['ids'][-1], t.eos_token_id)
            pair, _ = encode_reward_pairs([{'prompt':prompt,'chosen':response,'rejected':response}],
                                          t, 1024, input_format='qwen-chat')
            self.assertEqual(pair[0][0], profile['ids'])

    def test_chat_truncation_preserves_wrapper_and_eos(self):
        t = self.tokenizer
        rows = [{'prompt':'INSTRUCTION ' + 'many words '*400 + ' FINAL QUESTION',
                 'chosen':'Good answer.', 'rejected':'Very long response '*250}]
        pair, stats = encode_reward_pairs(rows, t, 128, input_format='qwen-chat',
                                         min_prompt_tokens=16, min_response_tokens=16)
        self.assertEqual(stats['lost_response_end_markers'], 0)
        for seq in pair[0]:
            self.assertLessEqual(len(seq), 128)
            self.assertEqual(seq[-1], t.eos_token_id)
            rendered = t.decode(seq)
            self.assertIn('<|im_start|>user', rendered)
            self.assertIn('<|im_start|>assistant', rendered)
        # The complete user message is identical for both candidates.
        users = [t.decode(s).split('<|im_start|>assistant')[0] for s in pair[0]]
        self.assertEqual(users[0], users[1])

    def test_no_truncation_preserves_all_tokens_and_rejects_overflow(self):
        row = {'prompt': 'Question ' * 400, 'chosen': 'Answer ' * 200,
               'rejected': 'Other answer ' * 300}
        expected = [chat_profile(self.tokenizer, row['prompt'], row[c])['ids']
                    for c in ('chosen', 'rejected')]
        longest = max(map(len, expected))
        pairs, stats = encode_reward_pairs([row], self.tokenizer, longest,
                                          input_format='qwen-chat', truncation_policy='none')
        self.assertEqual(pairs[0], expected)
        self.assertEqual(stats['truncated'], 0)
        self.assertEqual(stats['max_original_tokens'], longest)
        with self.assertRaisesRegex(ValueError, 'no tokens were removed'):
            encode_reward_pairs([row], self.tokenizer, longest-1,
                                input_format='qwen-chat', truncation_policy='none')

    def test_plain_compatibility(self):
        from embed_helpsteer2 import format_input
        t = self.tokenizer
        row = {'prompt':'Question', 'chosen':'First answer.', 'rejected':'Second answer.'}
        pair, stats = encode_reward_pairs([row], t, 8)
        expected = t([format_input(row['prompt'],row[c]) for c in ('chosen','rejected')],
                     truncation=False, padding=False)['input_ids']
        self.assertEqual(pair[0], [v[:8] for v in expected])

    def test_classifier_scores_final_eos_with_padding(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForSequenceClassification
        t = self.tokenizer
        pair, _ = encode_reward_pairs([{'prompt':'Q','chosen':'Short','rejected':'A longer response.'}],
                                      t, 128, input_format='qwen-chat')
        inputs = t.pad({'input_ids':pair[0]}, return_tensors='pt')
        config = Qwen3Config(vocab_size=len(t), hidden_size=16, intermediate_size=32,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                            head_dim=8, num_labels=1, pad_token_id=t.pad_token_id)
        model = Qwen3ForSequenceClassification(config).eval()
        with torch.no_grad():
            outputs = model(**inputs).logits
            hidden = model.model(**inputs).last_hidden_state
            indices = inputs['attention_mask'].sum(dim=1)-1
            self.assertTrue(torch.all(inputs['input_ids'][torch.arange(2),indices] == t.eos_token_id))
            expected = model.score(hidden)[torch.arange(2),indices]
        torch.testing.assert_close(outputs, expected)
