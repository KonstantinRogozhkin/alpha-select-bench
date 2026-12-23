import json
import unittest

from alphaselect.format_check import RECEIPT, direct_prompt, replay
from alphaselect.v01 import generate_v01 as generate
from alphaselect.v01 import prompt_v01 as prompt


class FormatCheck(unittest.TestCase):
    def test_changes_only_the_instruction(self):
        for case, _ in generate("public"):
            literal = direct_prompt(case, "literal")
            descriptive = direct_prompt(case, "descriptive")
            self.assertIn("/app/answer.json", prompt(case))
            self.assertIn('{"action":"ID"}', literal)
            self.assertNotIn('{"action":"ID"}', descriptive)
            for text in (literal, descriptive):
                self.assertNotIn("/app/answer.json", text)
                self.assertEqual(
                    text.split("Use the exact")[1], prompt(case).split("Use the exact")[1]
                )

    def test_rescore_all_repeats_and_fail_on_missing_observation(self):
        cases = generate("public")
        rows = json.loads(RECEIPT.read_text())
        results = replay(cases, rows)
        self.assertEqual(results["literal"]["literal_ID"], 84)
        for arm, feasible, correct in [("literal", 5, 3), ("descriptive", 57, 19)]:
            self.assertEqual(results[arm]["attempts"], 90)
            self.assertEqual(results[arm]["feasible"], feasible)
            self.assertEqual(results[arm]["correct"], correct)
        rows[cases[0][0]["id"]]["literal"].pop()
        with self.assertRaises(ValueError):
            replay(cases, rows)
