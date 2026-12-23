"""Kaggle Benchmarks Python SDK adapter for AlphaSelectBench v0.2.

Zero mandatory dependencies: ``kaggle_benchmarks`` is imported lazily only when
``register_kaggle_tasks()`` is called without an injected module.
"""

from __future__ import annotations

import json
from statistics import fmean
from typing import Any

from .cases import DEFAULT_PAIRS_PER_FAMILY, generate
from .grade import evaluate, unique_fields
from .harbor import prompt


def extract_action_from_text(text: str | None) -> dict[str, Any] | None:
    """Strictly parse a raw JSON object reply (matching the Harbor contract)."""
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw or len(raw.encode("utf-8")) > 1024:
        return None
    try:
        parsed = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def score_response(
    text: str | None, key: dict[str, Any], case: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Grade one raw model response string against a benchmark key."""
    return evaluate(extract_action_from_text(text), key, case=case)


def _load_kbench(kbench_module: Any | None = None) -> Any:
    if kbench_module is not None:
        return kbench_module
    import kaggle_benchmarks as kbench  # type: ignore[import-not-found]

    return kbench


def register_kaggle_tasks(
    kbench_module: Any | None = None,
    *,
    seed: str = "public",
    track: str = "explicit",
    pairs_per_family: int = DEFAULT_PAIRS_PER_FAMILY,
) -> dict[str, Any]:
    """Register AlphaSelectBench single-case and full-suite ``@kbench.task`` callables."""
    kb = _load_kbench(kbench_module)
    pairs = generate(seed, pairs_per_family=pairs_per_family)

    @kb.task(
        name=f"alpha_select_case_{track}",
        description="Single AlphaSelectBench decision under heterogeneous historical evidence.",
    )
    def alpha_select_case(llm: Any, case: dict[str, Any], key: dict[str, Any]) -> float:
        reply = llm.prompt(prompt(case, track=track, direct=True))
        result = score_response(reply, key, case=case)
        assertions = getattr(kb, "assertions", None)
        if assertions is not None:
            if hasattr(assertions, "assert_true"):
                assertions.assert_true(
                    result["valid_format"],
                    expectation="Response must be a valid single JSON object with key 'action'.",
                )
                assertions.assert_true(
                    result["feasible"],
                    expectation="Chosen action must satisfy all task feasibility constraints.",
                )
                assertions.assert_true(
                    result["correct"],
                    expectation="Chosen action should match the exact development decision rule.",
                )
        return float(result["score"])

    @kb.task(
        name=f"alpha_select_bench_{track}",
        description=(
            f"AlphaSelectBench v0.2 ({track} track): {len(pairs)} paired tasks across "
            "cohort weighting, heteroskedastic scaling, ensemble blending, and FWER discovery."
        ),
    )
    def alpha_select_bench(llm: Any) -> float:
        scores: list[float] = []
        for case, key in pairs:
            reply = llm.prompt(prompt(case, track=track, direct=True))
            scores.append(float(score_response(reply, key, case=case)["score"]))
        return float(fmean(scores))

    return {
        "case_task": alpha_select_case,
        "suite_task": alpha_select_bench,
        "n_cases": len(pairs),
        "track": track,
        "pairs": pairs,
    }
