import json
import tempfile
import tomllib
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from alphaselect.__main__ import build
from alphaselect.cases import FAMILIES, generate, utilities
from alphaselect.controls import naive, policy
from alphaselect.grade import evaluate, read_answer
from alphaselect.harbor import prompt
from alphaselect.report import summarize


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.cases = generate("public")

    def test_replay_and_isolation(self):
        self.assertEqual(self.cases, generate("public"))
        self.assertEqual(Counter(c["family"] for c, _ in self.cases), dict.fromkeys(FAMILIES, 10))
        ids = {c["id"] for c, _ in self.cases}
        self.assertEqual(len(ids), 30)
        self.assertTrue(ids.isdisjoint(c["id"] for c, _ in generate("other")))
        for case, key in self.cases:
            self.assertEqual(key["utility"], utilities(case, key["future"]))
            self.assertNotIn(key["pair"], prompt(case))
            self.assertTrue(case.keys().isdisjoint(key))
            self.assertEqual(utilities(case).keys(), key["utility"].keys())

    def test_pair_semantics(self):
        pairs = defaultdict(list)
        for case, key in self.cases:
            pairs[key["pair"]].append(case)
        self.assertEqual(len(pairs), 15)
        for a, b in pairs.values():
            self.assertEqual(a["family"], b["family"])
            if a["family"] == "cohort":
                self.assertEqual(utilities(a), utilities(b))
                self.assertNotEqual(naive(a), naive(b))
            elif a["family"] == "ensemble":
                self.assertEqual(a["incumbent"], b["incumbent"])
                self.assertEqual(naive(a), naive(b))
            else:
                self.assertNotEqual(a["trials"], b["trials"])
                self.assertCountEqual(a["candidates"], b["candidates"])

    def test_policy_and_regret_are_independent(self):
        key = dict(policy="A", utility={"A": 0, "B": 2, "C": 3})
        self.assertEqual(evaluate({"action": "A"}, key)["score"], 0.5)
        self.assertAlmostEqual(evaluate({"action": "B"}, key)["score"], 1 / 3)
        self.assertEqual(evaluate({"action": "C"}, key)["score"], 0.5)
        key["utility"] = {"A": 0}
        self.assertEqual(evaluate({"action": "A"}, key)["score"], 1)
        for bad in (None, {}, [], {"action": []}, {"action": "A", "hint": 1}, {"action": "C"}):
            self.assertEqual(evaluate(bad, key)["score"], 0)

    def test_gate_applies_to_total_search_and_includes_boundary(self):
        case = dict(family="discovery", trials=100, candidates=[dict(id="X", p=0.0005, gain=2)])
        self.assertEqual(policy(case), "X")
        case["trials"] += 1
        self.assertEqual(policy(case), "abstain")
        self.assertNotIn("X", utilities(case))

    def test_parser_rejects_duplicate_keys_and_oversized_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.json"
            self.assertIsNone(read_answer(path))
            for body in (b'{"action":"a","action":"b"}', b"\xff", b"{}" + b" " * 1024):
                path.write_bytes(body)
                self.assertIsNone(read_answer(path))

    def test_private_build_is_disjoint_and_keeps_replay_out_of_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            build(root, True)
            with self.assertRaises(FileExistsError):
                build(root, True)
            records = json.loads((root / "records.json").read_text())
            self.assertEqual(len(list((root / "prompts").iterdir())), 30)
            for case, key in records:
                name = case["id"]
                task = root / "tasks" / f"asb-{name}"
                self.assertEqual((root / "prompts" / f"{name}.md").read_text(), prompt(case))
                cfg = tomllib.loads((task / "task.toml").read_text())
                self.assertEqual(cfg["verifier"]["environment_mode"], "separate")
                self.assertEqual([a["source"] for a in cfg["artifacts"]], ["/app/answer.json"])
                env = task / "environment"
                self.assertEqual([p.name for p in env.iterdir()], ["docker-compose.yaml"])
                self.assertIn("network_mode: none", (env / "docker-compose.yaml").read_text())
                self.assertEqual(json.loads((task / "tests/key.json").read_text()), key)

    def test_public_controls(self):
        def run(fn):
            return summarize(self.cases, lambda case: {"action": fn(case)})

        self.assertEqual(run(naive)["overall"]["correct"], 0.5)
        self.assertEqual(run(policy)["paired_correct"], 15)
        self.assertAlmostEqual(run(policy)["overall"]["score"], 0.983333)
        self.assertEqual(summarize(self.cases, lambda _: None)["overall"]["score"], 0)
