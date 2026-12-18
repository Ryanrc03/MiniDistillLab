import json
import shutil
import tempfile
import unittest
from pathlib import Path

from rewrite.collect import completion, load_labels
from rewrite.data import make_row, teacher_prompt, validate_rows
from task import LABELS, ROOT


class RewriteDataTest(unittest.TestCase):
    def test_prompt_only_contains_original_message_and_rules(self):
        query = "why was i chargged"
        prompt = teacher_prompt(query)
        self.assertEqual(prompt.count(query), 1)
        for intent in LABELS:
            self.assertNotIn(intent, prompt)

    def test_cached_label_mapping(self):
        row = make_row(0, "q", 4, "Q?")
        self.assertEqual(row, dict(sample_id=0, query="q",
                                   intent="cash_withdrawal_not_recognised", rewrite="Q?"))
        self.assertRaises(ValueError, make_row, 0, "q", -1, "Q?")

    def test_reject_missing_duplicate_reordered_and_wrong_text(self):
        a, b = make_row(0, "q", 4, "Q?"), make_row(1, "r", 1, "R?")
        validate_rows([a, b], ["q", "r"])
        for rows in ([a], [a, a], [b, a], [a, dict(b, query="s")],
                     [a, dict(b, rewrite="  ")], [a, dict(b, intent="other")]):
            with self.assertRaises(ValueError):
                validate_rows(rows, ["q", "r"])

    def test_cache_disagreement_even_after_pilot_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for name in ["metrics.json", "answers.npy", "greedy.jsonl"]:
                shutil.copyfile(ROOT / "runs_blackbox/teacher" / name, path / name)
            self.assertEqual(load_labels(path)[:3], [4, 4, 7])
            raw = path / "greedy.jsonl"
            lines = raw.read_text().splitlines()
            lines[-1] = json.dumps(dict(json.loads(lines[-1]), response="?"))
            raw.write_text("\n".join(lines))
            self.assertRaises(ValueError, load_labels, path)

    def test_first_eos_including_shared_pad_token(self):
        self.assertEqual(completion([8, 9, 1, 2, 2], [1, 2]), ([8, 9], 3, "eos"))
        self.assertEqual(completion([8, 2, 2], [1, 2]), ([8], 2, "eos"))
        self.assertEqual(completion([8, 9], [1, 2]), ([8, 9], 2, "length"))
