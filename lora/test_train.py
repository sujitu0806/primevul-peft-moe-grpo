from pathlib import Path
from types import SimpleNamespace
import unittest

from lora.pilot import select_pairs, select_trainable_pairs, supervised_answer
from lora.train import checkpoint_directory, encode_supervised_example, ensure_trainable_checkpointing


class CharacterTokenizer:
    eos_token = "<eos>"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.last_messages = messages
        rendered = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    def __call__(self, text, *, add_special_tokens, truncation):
        return {"input_ids": [ord(character) for character in text]}

    def decode(self, token_ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        return "".join(chr(token) for token in token_ids)


class TrainingEncodingTests(unittest.TestCase):
    def test_pilot_selects_whole_pairs(self):
        rows = [
            {"pair_id": f"p{pair}", "label": label}
            for pair in range(4)
            for label in (1, 0)
        ]
        selected = select_pairs(rows, pairs=2, seed=3)
        pair_ids = {row["pair_id"] for row in selected}
        self.assertEqual(len(pair_ids), 2)
        for pair_id in pair_ids:
            self.assertEqual({row["label"] for row in selected if row["pair_id"] == pair_id}, {0, 1})

    def test_pilot_keeps_pairs_inside_the_context_window(self):
        rows = []
        for pair in range(4):
            text = "x" * (20000 if pair < 2 else 20)
            for label in (1, 0):
                rows.append({
                    "pair_id": f"p{pair}",
                    "label": label,
                    "func": f"{text}-{label}",
                })
        selected = select_pairs(rows, pairs=2, seed=1)
        self.assertTrue(all(len(row["func"]) <= 4000 for row in selected))
        self.assertEqual(len({row["pair_id"] for row in selected}), 2)

    def test_trainable_pairs_drop_examples_that_would_be_truncated(self):
        rows = []
        for pair, size in enumerate((20, 5000)):
            for label in (1, 0):
                rows.append({
                    "pair_id": f"p{pair}",
                    "label": label,
                    "task": "detection",
                    "func": f"int f(void) {{ return {pair + label}; }}" + ("x" * size),
                    "target_text": "YES" if label else "NO",
                })
        selected = select_trainable_pairs(
            rows, CharacterTokenizer(), pairs=1, seed=0, max_length=1200
        )
        self.assertEqual({row["pair_id"] for row in selected}, {"p0"})
        self.assertTrue(
            supervised_answer(CharacterTokenizer(), selected[0], 1200).startswith(
                selected[0]["target_text"]
            )
        )

    def test_detection_score_uses_the_trained_answer_tokens(self):
        from lora.evaluate import _render_full_ids

        tokenizer = CharacterTokenizer()
        full_ids, completion_start = _render_full_ids(
            tokenizer,
            "detection",
            "int f(void) { return 0; }",
            "YES",
            cwe=None,
        )
        target = tokenizer("YES<eos>", add_special_tokens=False, truncation=False)["input_ids"]
        self.assertEqual(full_ids[completion_start:], target)

    def test_only_assistant_target_receives_loss(self):
        tokenizer = CharacterTokenizer()
        example = {
            "task": "detection",
            "func": "int f(void) { return 0; }",
            "target_text": "NO",
        }
        encoded = encode_supervised_example(tokenizer, example, max_length=4096)
        prompt_tokens = encoded["prompt_tokens"]
        self.assertTrue(all(label == -100 for label in encoded["labels"][:prompt_tokens]))
        self.assertEqual(
            encoded["labels"][prompt_tokens:],
            tokenizer("NO<eos>", add_special_tokens=False, truncation=False)["input_ids"],
        )
        self.assertEqual(encoded["labels"][prompt_tokens:], encoded["input_ids"][prompt_tokens:])

    def test_function_is_truncated_without_truncating_target(self):
        tokenizer = CharacterTokenizer()
        target = "int fixed(void) { return 0; }"
        example = {
            "task": "repair",
            "func": "int vulnerable(void) {" + "x++;" * 200 + "}",
            "target_text": target,
            "cwe": "CWE-119",
        }
        full = encode_supervised_example(tokenizer, example, max_length=600)
        self.assertTrue(full["truncated"])
        self.assertEqual(len(full["input_ids"]), 600)
        target_ids = tokenizer(target + "<eos>", add_special_tokens=False, truncation=False)["input_ids"]
        self.assertEqual(full["labels"][-len(target_ids):], target_ids)

    def test_drive_checkpoints_stay_on_local_scratch(self):
        drive_run = checkpoint_directory(
            Path("/content/drive/MyDrive/primevul_qwen_lora/runs/pilot_1_5b")
        )
        self.assertEqual(drive_run, Path("/content/primevul_lora_checkpoints/pilot_1_5b"))
        local_run = checkpoint_directory(Path("/tmp/pilot_1_5b"))
        self.assertEqual(local_run, Path("/tmp/pilot_1_5b/checkpoints"))

    def test_checkpointing_enables_input_grads_on_the_base_model(self):
        class Base:
            def __init__(self):
                self.config = SimpleNamespace(use_cache=True)
                self.calls = 0

            def enable_input_require_grads(self):
                self.calls += 1

        class Wrapper:
            def __init__(self):
                self.base = Base()

            def get_base_model(self):
                return self.base

        wrapper = Wrapper()
        ensure_trainable_checkpointing(wrapper)
        self.assertFalse(wrapper.base.config.use_cache)
        self.assertEqual(wrapper.base.calls, 1)

    def test_target_too_large_is_rejected(self):
        tokenizer = CharacterTokenizer()
        example = {
            "task": "repair",
            "func": "int f(void) { return 0; }",
            "target_text": "x" * 1000,
        }
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            encode_supervised_example(tokenizer, example, max_length=100)


if __name__ == "__main__":
    unittest.main()
