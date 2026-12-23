import json
import tempfile
import tomllib
import unittest
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from alphaselect.__main__ import build
from alphaselect.cases import ABSTAIN, FAMILIES, generate, utilities
from alphaselect.controls import (
    combined_shortcut,
    heavier_stratum,
    mean_centered,
    naive,
    policy,
    sign_flip,
)
from alphaselect.grade import evaluate, read_answer
from alphaselect.harbor import TRACKS, prompt
from alphaselect.report import summarize, summarize_repeats


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.cases = generate("public")

    def test_replay_and_isolation(self):
        self.assertEqual(self.cases, generate("public"))
        self.assertEqual(len(self.cases), 120)
        self.assertEqual(Counter(c["family"] for c, _ in self.cases), dict.fromkeys(FAMILIES, 30))
        ids = {c["id"] for c, _ in self.cases}
        self.assertEqual(len(ids), 120)
        self.assertTrue(ids.isdisjoint(c["id"] for c, _ in generate("other")))
        for case, key in self.cases:
            self.assertEqual(key["utility"], utilities(case, key["future"]))
            for track in TRACKS:
                rendered = prompt(case, track=track)
                self.assertNotIn(key["pair"], rendered)
                self.assertNotIn('{"action":"ID"}', rendered)
            self.assertTrue(case.keys().isdisjoint(key))
            self.assertEqual(utilities(case).keys(), key["utility"].keys())
            self.assertIn(key["policy"], key["policy_actions"])

    def test_pair_semantics_all_families(self):
        pairs = defaultdict(list)
        for case, key in self.cases:
            pairs[key["pair"]].append((case, key))
        self.assertEqual(len(pairs), 60)

        cohort_flips = 0
        scaling_mc_reversals = 0
        disc_abstain = 0
        ens_abstain = 0
        for items in pairs.values():
            (a, ka), (b, kb) = items
            self.assertEqual(a["family"], b["family"])
            fam = a["family"]
            if fam == "cohort":
                self.assertEqual(utilities(a), utilities(b))
                cohort_flips += naive(a) != naive(b)
            elif fam == "scaling":
                scaling_mc_reversals += (mean_centered(a) != ka["policy"]) + (
                    mean_centered(b) != kb["policy"]
                )
            elif fam == "ensemble":
                self.assertEqual(a["incumbent"], b["incumbent"])
                self.assertEqual(a["blend_weight"], b["blend_weight"])
                ens_abstain += (ka["policy"] == ABSTAIN) + (kb["policy"] == ABSTAIN)
            else:
                self.assertNotEqual(a["trials"], b["trials"])
                self.assertCountEqual(a["candidates"], b["candidates"])
                disc_abstain += (ka["policy"] == ABSTAIN) + (kb["policy"] == ABSTAIN)

        self.assertGreaterEqual(cohort_flips, 12)
        self.assertGreaterEqual(scaling_mc_reversals, 10)
        self.assertGreaterEqual(ens_abstain, 4)
        self.assertGreaterEqual(disc_abstain, 6)

    def test_policy_regret_and_error_taxonomy(self):
        key = dict(policy="A", policy_actions=["A"], utility={"A": 0.0, "B": 2.0, "C": 3.0})
        case = dict(family="discovery", candidates=[dict(id="A"), dict(id="B"), dict(id="X")])
        self.assertEqual(evaluate({"action": "A"}, key, case)["score"], 0.5)
        self.assertAlmostEqual(evaluate({"action": "B"}, key, case)["score"], 1 / 3)
        self.assertEqual(evaluate({"action": "C"}, key, case)["score"], 0.5)

        ev_bad_fmt = evaluate(None, key, case)
        self.assertFalse(ev_bad_fmt["valid_format"])
        self.assertEqual(ev_bad_fmt["infeasible_reason"], "invalid_format")

        ev_placeholder = evaluate({"action": "ID"}, key, case)
        self.assertTrue(ev_placeholder["valid_format"])
        self.assertTrue(ev_placeholder["literal_placeholder"])
        self.assertEqual(ev_placeholder["infeasible_reason"], "literal_placeholder")

        ev_bonf = evaluate({"action": "X"}, key, case)
        self.assertTrue(ev_bonf["valid_format"])
        self.assertFalse(ev_bonf["feasible"])
        self.assertEqual(ev_bonf["infeasible_reason"], "bonferroni_ineligible")

        cohort_key = dict(policy="A", policy_actions=["A"], utility={"A": 0.7, "B": 0.5})
        cohort_case = dict(family="cohort", candidates=[dict(id="A"), dict(id="B")])
        ev_abstain = evaluate({"action": "abstain"}, cohort_key, cohort_case)
        self.assertEqual(ev_abstain["infeasible_reason"], "abstention_forbidden")

    def test_exact_decimal_bonferroni_boundary(self):
        # 0.0001 * 500 = 0.05 passes exactly even under Decimal arithmetic.
        case = dict(family="discovery", trials=500, candidates=[dict(id="X", p=0.0001, gain=2.0)])
        self.assertEqual(Decimal(str(0.0001)) * Decimal(500), Decimal("0.05"))
        self.assertEqual(policy(case), "X")
        case["trials"] = 501
        self.assertEqual(policy(case), ABSTAIN)
        self.assertNotIn("X", utilities(case))

    def test_discovery_negative_gain_prefers_abstain(self):
        case = dict(family="discovery", trials=100, candidates=[dict(id="X", p=0.00001, gain=-0.5)])
        self.assertIn("X", utilities(case))
        self.assertEqual(policy(case), ABSTAIN)

    def test_parser_rejects_duplicate_keys_and_oversized_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.json"
            self.assertIsNone(read_answer(path))
            for body in (b'{"action":"a","action":"b"}', b"\xff", b"{}" + b" " * 1024):
                path.write_bytes(body)
                self.assertIsNone(read_answer(path))

    def test_private_build_and_harbor_network_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            manifest = build(root, True, track="diagnostic")
            self.assertEqual(manifest["n_cases"], 120)
            self.assertEqual(manifest["track"], "diagnostic")
            with self.assertRaises(FileExistsError):
                build(root, True)
            records = json.loads((root / "records.json").read_text())
            self.assertTrue((root / "manifest.json").is_file())
            self.assertTrue((root / "prompts" / "manifest.json").is_file())
            prompt_files = [p for p in (root / "prompts").iterdir() if p.suffix == ".md"]
            self.assertEqual(len(prompt_files), 120)
            for case, key in records[:12]:
                name = case["id"]
                task = root / "tasks" / f"asb-{name}"
                self.assertEqual(
                    (root / "prompts" / f"{name}.md").read_text(),
                    prompt(case, track="diagnostic"),
                )
                cfg = tomllib.loads((task / "task.toml").read_text())
                self.assertEqual(cfg["verifier"]["environment_mode"], "separate")
                self.assertEqual(cfg["verifier"]["network_mode"], "no-network")
                self.assertEqual(cfg["environment"]["network_mode"], "no-network")
                self.assertEqual([a["source"] for a in cfg["artifacts"]], ["/app/answer.json"])
                self.assertEqual(json.loads((task / "tests/key.json").read_text()), key)
                self.assertEqual(json.loads((task / "tests/case.json").read_text()), case)

    def test_public_controls_and_shortcut_resistance(self):
        def run(fn):
            return summarize(self.cases, lambda case: {"action": fn(case)})

        pol = run(policy)
        self.assertEqual(pol["paired_correct"], 60)
        self.assertGreaterEqual(pol["overall"]["score"], 0.93)
        self.assertLess(run(naive)["overall"]["score"], 0.60)
        self.assertLess(run(heavier_stratum)["by_family"]["cohort"]["score"], 0.75)
        self.assertLess(run(mean_centered)["by_family"]["scaling"]["score"], 0.70)
        self.assertLess(run(sign_flip)["by_family"]["ensemble"]["score"], 0.72)
        self.assertLess(run(combined_shortcut)["overall"]["score"], 0.70)
        self.assertEqual(summarize(self.cases, lambda _: None)["overall"]["score"], 0.0)

    def test_multi_repeat_summary(self):
        rep = summarize_repeats(
            self.cases,
            [
                lambda c: {"action": policy(c)},
                lambda c: {"action": naive(c)},
                lambda c: {"action": policy(c)},
            ],
        )
        self.assertEqual(rep["n_tasks"], 120)
        self.assertEqual(rep["n_repeats"], 3)
        self.assertEqual(rep["pass_at_k"], 1.0)
        self.assertGreater(rep["flip_rate"], 0.30)
