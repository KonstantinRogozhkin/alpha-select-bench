import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from alphaselect.__main__ import build
from alphaselect.audit import run_audit
from alphaselect.controls import policy
from alphaselect.eval_runner import build_provider_call, run_eval
from alphaselect.kaggle_bench import extract_action_from_text, register_kaggle_tasks


class _FakeAssertions:
    def __init__(self):
        self.calls = []

    def assert_true(self, value, expectation=""):
        self.calls.append((bool(value), expectation))


class _FakeKBench:
    def __init__(self):
        self.registered = []
        self.assertions = _FakeAssertions()

    def task(self, name, description=""):
        def _wrap(fn):
            self.registered.append((name, description, fn))
            return fn

        return _wrap


class _FakeLLM:
    def __init__(self, reply_fn):
        self.reply_fn = reply_fn

    def prompt(self, text):
        return self.reply_fn(text)


class KaggleAndAuditTests(unittest.TestCase):
    def test_extract_action_strict(self):
        self.assertEqual(extract_action_from_text('{"action":"A"}'), {"action": "A"})
        self.assertIsNone(extract_action_from_text('```json\n{"action":"A"}\n```'))
        self.assertIsNone(extract_action_from_text('{"action":"A","action":"B"}'))
        self.assertIsNone(extract_action_from_text("A"))

    def test_kaggle_adapter_registers_and_scores_with_mock_sdk(self):
        kb = _FakeKBench()
        bundle = register_kaggle_tasks(kb, seed="public", track="explicit", pairs_per_family=2)
        self.assertEqual(bundle["n_cases"], 16)
        self.assertEqual(len(kb.registered), 2)

        case, key = bundle["pairs"][0]
        good_llm = _FakeLLM(lambda _text: json.dumps({"action": policy(case)}))
        score = bundle["case_task"](good_llm, case, key)
        self.assertGreaterEqual(score, 0.5)
        self.assertTrue(all(flag for flag, _ in kb.assertions.calls[-3:]))

        by_prompt = {c["id"]: policy(c) for c, _ in bundle["pairs"]}

        def _suite_reply(text):
            last_line = [ln for ln in text.splitlines() if ln.strip()][-1]
            cid = json.loads(last_line)["id"]
            return json.dumps({"action": by_prompt[cid]})

        suite_score = bundle["suite_task"](_FakeLLM(_suite_reply))
        self.assertGreaterEqual(suite_score, 0.85)

    def test_eval_runner_and_provider_adapters_mocked(self):
        openai_call = build_provider_call(
            "openai",
            "gpt-test",
            post_json=lambda *_: {"choices": [{"message": {"content": '{"action":"A"}'}}]},
        )
        self.assertEqual(openai_call("hi"), '{"action":"A"}')

        anthropic_call = build_provider_call(
            "anthropic",
            "claude-test",
            post_json=lambda *_: {"content": [{"type": "text", "text": '{"action":"B"}'}]},
        )
        self.assertEqual(anthropic_call("hi"), '{"action":"B"}')

        gemini_call = build_provider_call(
            "gemini",
            "gemini-test",
            post_json=lambda *_: {
                "candidates": [{"content": {"parts": [{"text": '{"action":"C"}'}]}}]
            },
        )
        self.assertEqual(gemini_call("hi"), '{"action":"C"}')

        ollama_call = build_provider_call(
            "ollama",
            "local-test",
            post_json=lambda *_: {"message": {"content": '{"action":"abstain"}'}},
        )
        self.assertEqual(ollama_call("hi"), '{"action":"abstain"}')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bench"
            out = Path(tmp) / "eval_out"
            build(root, False, track="explicit", pairs_per_family=1)
            records = json.loads((root / "records.json").read_text())
            by_id = {c["id"]: policy(c) for c, _ in records}

            def _mock_llm(text):
                cid = json.loads([ln for ln in text.splitlines() if ln.strip()][-1])["id"]
                return json.dumps({"action": by_id[cid]})

            res = run_eval(
                root,
                provider="openai",
                model="mock-policy",
                out_dir=out,
                track="explicit",
                repeats=2,
                call_fn=_mock_llm,
            )
            self.assertEqual(res["report"]["n_tasks"], 8)
            self.assertEqual(res["report"]["n_repeats"], 2)
            self.assertEqual(res["report"]["flip_rate"], 0.0)
            self.assertTrue((out / "eval_manifest.json").is_file())
            self.assertTrue((out / "report.json").is_file())
            self.assertTrue(isinstance(SimpleNamespace(**res["manifest"]).records_sha256, str))

    def test_fast_audit_smoke(self):
        report = run_audit(n_seeds=10, pairs_per_family=15)
        self.assertEqual(report["total_tasks_audited"], 1200)
        self.assertTrue(report["checks"]["policy_paired_perfect"])
        self.assertTrue(report["checks"]["cohort_naive_flips_ge_060"])
