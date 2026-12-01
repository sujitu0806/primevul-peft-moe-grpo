from types import SimpleNamespace
import unittest

import torch

from lora.evaluate import score_detection_rows


class CharacterChatTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    eos_token = "<eos>"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        rendered = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        else:
            rendered += "<end>"
        return rendered

    def __call__(self, text, *, add_special_tokens, truncation):
        return {"input_ids": [ord(character) for character in text]}

    def decode(self, token_ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        return "".join(chr(token) for token in token_ids)


class UniformModel:
    device = torch.device("cpu")

    def __call__(self, *, input_ids, attention_mask):
        batch, length = input_ids.shape
        return SimpleNamespace(logits=torch.zeros(batch, length, 256))


class EvaluationScoringTests(unittest.TestCase):
    def test_detection_scoring_truncates_to_fixed_context(self):
        rows = [{
            "example_id": "x",
            "idx": 1,
            "pair_id": None,
            "label": 1,
            "func": "int f(void) {" + "x++;" * 200 + "}",
        }]
        predictions = score_detection_rows(
            UniformModel(),
            CharacterChatTokenizer(),
            rows,
            max_total_tokens=400,
            batch_size=1,
        )
        self.assertTrue(predictions[0]["truncated"])
        self.assertGreater(predictions[0]["score"], 0.0)
        self.assertLess(predictions[0]["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
