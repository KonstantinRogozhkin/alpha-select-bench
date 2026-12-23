"""Shared local and isolated verifier. No evaluation of submitted code."""

import json
from pathlib import Path

LITERAL_PLACEHOLDERS = frozenset({"ID", "<id>", "<ID>", "candidate_id"})


def unique_fields(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def _infeasible_reason(action, values, case=None):
    if action in LITERAL_PLACEHOLDERS:
        return "literal_placeholder"
    if action == "abstain" and "abstain" not in values:
        return "abstention_forbidden"
    if isinstance(case, dict) and case.get("family") == "discovery":
        candidate_ids = {row.get("id") for row in case.get("candidates", [])}
        if action in candidate_ids:
            return "bonferroni_ineligible"
    return "unknown_action"


def evaluate(answer, key, case=None):
    values = key["utility"]
    if not isinstance(answer, dict) or set(answer) != {"action"}:
        return dict(
            score=0.0,
            correct=False,
            feasible=False,
            valid_format=False,
            literal_placeholder=False,
            infeasible_reason="invalid_format",
            regret=1.0,
        )
    action = answer["action"]
    if not isinstance(action, str):
        return dict(
            score=0.0,
            correct=False,
            feasible=False,
            valid_format=False,
            literal_placeholder=False,
            infeasible_reason="invalid_format",
            regret=1.0,
        )
    is_placeholder = action in LITERAL_PLACEHOLDERS
    if action not in values:
        return dict(
            score=0.0,
            correct=False,
            feasible=False,
            valid_format=True,
            literal_placeholder=is_placeholder,
            infeasible_reason=_infeasible_reason(action, values, case),
            regret=1.0,
        )
    high, low = max(values.values()), min(values.values())
    regret = (high - values[action]) / (high - low) if high > low else 0.0
    policy_actions = key.get("policy_actions") or [key["policy"]]
    correct = action in policy_actions
    return dict(
        score=(correct + 1.0 - regret) / 2.0,
        correct=correct,
        feasible=True,
        valid_format=True,
        literal_placeholder=False,
        infeasible_reason=None,
        regret=regret,
    )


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
    case_path = Path("/tests/case.json")
    case = json.loads(case_path.read_text()) if case_path.is_file() else None
    result = evaluate(read_answer(Path("/app/answer.json")), key, case=case)
    out_dir = Path("/logs/verifier")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reward.txt").write_text(str(result["score"]) + "\n")
    (out_dir / "details.json").write_text(json.dumps(result, sort_keys=True) + "\n")
