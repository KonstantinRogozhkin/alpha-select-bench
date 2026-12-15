"""Shared local and isolated verifier. No evaluation of submitted code."""

import json
from pathlib import Path


def unique_fields(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def evaluate(answer, key):
    values = key["utility"]
    if not isinstance(answer, dict) or set(answer) != {"action"}:
        return dict(score=0.0, correct=False, feasible=False, regret=1.0)
    action = answer["action"]
    if not isinstance(action, str) or action not in values:
        return dict(score=0.0, correct=False, feasible=False, regret=1.0)
    high, low = max(values.values()), min(values.values())
    regret = (high - values[action]) / (high - low) if high > low else 0.0
    correct = action == key["policy"]
    return dict(score=(correct + 1 - regret) / 2, correct=correct, feasible=True, regret=regret)


def read_answer(path):
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(1025)
        if len(data) <= 1024:
            return json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except (OSError, ValueError, RecursionError):
        pass
    return None


if __name__ == "__main__":
    key = json.loads(Path("/tests/key.json").read_text())
    result = evaluate(read_answer(Path("/app/answer.json")), key)
    Path("/logs/verifier/reward.txt").write_text(str(result["score"]) + "\n")
