"""Replay the public response-format diagnostic or repeat it locally with MLX."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from .grade import evaluate, read_answer
from .v01 import generate_v01 as generate
from .v01 import prompt_v01 as prompt

ARMS = ("literal", "descriptive")
SEEDS = (111, 222, 333)
RECEIPT = Path(__file__).resolve().parents[1] / "examples/format-check.json"


def direct_prompt(case, arm):
    """Convert only the file instruction to direct output. Keep the Harbor task frozen."""
    original = 'Write only {"action":"ID"} to /app/answer.json.'
    replacement = {
        "literal": 'Write only {"action":"ID"} as your entire reply.',
        "descriptive": 'Return only one JSON object with a single key "action". '
        "Its string value must be your chosen candidate or allowed abstention.",
    }
    text = prompt(case)
    if text.count(original) != 1:
        raise ValueError("Expected the v0.1 file instruction exactly once")
    return text.replace(original, replacement[arm])


def action(path):
    answer = read_answer(path)
    if isinstance(answer, dict) and set(answer) == {"action"} and isinstance(answer["action"], str):
        return answer["action"]
    return None


def replay(cases, rows):
    if set(rows) != {case["id"] for case, _ in cases}:
        raise ValueError("Receipt must cover exactly the public cases")
    results = {}
    for arm in ARMS:
        scores = []
        copied = 0
        invalid = 0
        for case, key in cases:
            row = rows[case["id"]]
            if (
                set(row) != set(ARMS)
                or not isinstance(row[arm], list)
                or len(row[arm]) != len(SEEDS)
            ):
                raise ValueError("Missing arm or repeat")
            for choice in row[arm]:
                if choice is not None and not isinstance(choice, str):
                    raise ValueError("Expected an action string or null")
                copied += choice == "ID"
                invalid += choice is None
                scores.append(evaluate({"action": choice}, key))
        results[arm] = {
            "attempts": len(scores),
            "invalid_shape": invalid,
            "literal_ID": copied,
            "feasible": sum(r["feasible"] for r in scores),
            "correct": sum(r["correct"] for r in scores),
            "score": round(fmean(r["score"] for r in scores), 6),
        }
    return results


def sample(cases, weights):
    import mlx.core as mx
    from mlx_lm import generate as complete
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(
        str(weights.resolve(strict=True)), tokenizer_config={"trust_remote_code": False}
    )
    rows = {c["id"]: {arm: [] for arm in ARMS} for c, _ in cases}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer.json"
        for arm in ARMS:
            for seed in SEEDS:
                for i, (case, _) in enumerate(cases):
                    chat = [{"role": "user", "content": direct_prompt(case, arm)}]
                    tokens = tokenizer.apply_chat_template(
                        chat, add_generation_prompt=True, tokenize=True
                    )
                    mx.random.seed(seed * 100 + i)
                    text = complete(
                        model,
                        tokenizer,
                        prompt=getattr(tokens, "input_ids", tokens),
                        sampler=make_sampler(temp=0.2),
                        max_tokens=48,
                        verbose=False,
                    )
                    path.write_text(text, encoding="utf-8")
                    rows[case["id"]][arm].append(action(path))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Local snapshot for a new run")
    args = parser.parse_args()
    cases = generate("public")
    if args.weights:
        rows = sample(cases, args.weights)
        print(json.dumps({"scores": replay(cases, rows), "actions": rows}, sort_keys=True))
    else:
        print(json.dumps(replay(cases, json.loads(RECEIPT.read_text())), indent=2))


if __name__ == "__main__":
    main()
