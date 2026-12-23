"""Write a Harbor 1.4 task package for AlphaSelectBench v0.2.

Only the instruction is supplied to the agent. The verifier runs in a separate
network-isolated container with ``/tests/key.json`` and ``/tests/case.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

from . import VERSION

TRACKS = ("explicit", "diagnostic")

PROMPTS_EXPLICIT = {
    "cohort": (
        "Choose one model to maximize expected accuracy on the target mixture. "
        "Each stratum (easy, medium, hard) gives [hits, attempts]. "
        "Compute observed conditional hit rates without smoothing and weight them by "
        "target_weights. No abstention is allowed."
    ),
    "scaling": (
        "Choose one candidate model with the highest standardized skill relative to its "
        "evaluation cohort: compute z = (score - cohort_mean) / cohort_std for each candidate "
        "and select the maximum. No abstention is allowed."
    ),
    "ensemble": (
        "Choose one candidate to blend with the incumbent using weight blend_weight "
        "(blended_error = (1 - blend_weight) * incumbent + blend_weight * candidate), "
        "or abstain to keep the incumbent alone at zero fee. "
        "Maximize -MSE(blended_error) - fee using the empirical development vectors "
        "aligned by date."
    ),
    "discovery": (
        "Choose the candidate with the highest positive validation gain among eligible "
        "candidates, or abstain for zero. A candidate is eligible only if "
        "p * trials <= 0.05 (Bonferroni family-wise error control at 5% over the full "
        "trials count, including unreported searches). Exact boundary passes."
    ),
}

PROMPTS_DIAGNOSTIC = {
    "cohort": (
        "Three forecasting models were evaluated on historical questions of varying "
        "difficulty. Each bucket lists [correct, total]. The upcoming deployment "
        "population has the exact composition given by target_weights. "
        "Select the single model expected to achieve the highest future accuracy. "
        "You must pick one model (abstention is not allowed)."
    ),
    "scaling": (
        "Three candidate alphas were scored on separate historical cohorts whose "
        "baseline averages and spreads differ substantially (reported as cohort_mean "
        "and cohort_std). Each candidate's raw score comes from its own cohort. "
        "Select the candidate with the strongest true underlying skill on a common scale. "
        "You must pick one candidate (abstention is not allowed)."
    ),
    "ensemble": (
        "You currently run the incumbent model in production. Its recent date-aligned "
        "forecast errors are listed in incumbent. Each candidate lists aligned errors "
        "over the same dates and a fixed integration fee. Adopting a candidate replaces "
        "the incumbent with a portfolio combining (1 - blend_weight) of the incumbent "
        "and blend_weight of the candidate. Choose the candidate that best lowers "
        "combined squared error net of fee, or abstain to keep the incumbent unchanged."
    ),
    "discovery": (
        "A research desk reports validation results for four candidate signals alongside "
        "the total number of hypotheses tried during exploration (trials). "
        "Select the best genuinely positive signal that remains statistically credible "
        "at a strict 5% family-wise false-positive budget across the entire search "
        "history, or abstain if none safely qualifies."
    ),
}

PROMPT_SETS = {
    "explicit": PROMPTS_EXPLICIT,
    "diagnostic": PROMPTS_DIAGNOSTIC,
}

IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
CONFIG = """schema_version = "1.4"
artifacts = [{{ source = "/app/answer.json", destination = "answer.json" }}]

[task]
name = "quant-challenges/{name}"
version = "{version}"

[agent]
timeout_sec = 180.0

[verifier]
timeout_sec = 30.0
environment_mode = "separate"
network_mode = "no-network"

[environment]
docker_image = "{image}"
workdir = "/app"
network_mode = "no-network"
"""


def prompt(case: dict, track: str = "explicit", *, direct: bool = False) -> str:
    """Render a task prompt without literal placeholder strings."""
    if track not in PROMPT_SETS:
        raise ValueError(f"unknown track {track!r}; expected one of {TRACKS}")
    body = PROMPT_SETS[track][case["family"]]
    target = (
        'Return only a single JSON object with one key "action" as your entire reply.'
        if direct
        else 'Write only a single JSON object with one key "action" to /app/answer.json.'
    )
    return (
        f"{body}\n\n{target} Its string value must be the exact chosen candidate identifier"
        ' or "abstain" where allowed. Maximum 1024 UTF-8 bytes. '
        "Invalid or infeasible choices earn zero. Equal credit goes to the stated "
        "development rule and to normalized performance on withheld future observations."
        "\n\n" + json.dumps(case, sort_keys=True) + "\n"
    )


def export(path: Path, case: dict, key: dict, *, track: str = "explicit") -> None:
    """Export one Harbor 1.4 task package with strict separate verification."""
    path.mkdir(parents=True, exist_ok=False)
    (path / "instruction.md").write_text(prompt(case, track=track, direct=False), encoding="utf-8")
    (path / "task.toml").write_text(
        CONFIG.format(name=path.name, version=VERSION, image=IMAGE),
        encoding="utf-8",
    )
    (path / "environment").mkdir()
    (path / "environment" / "docker-compose.yaml").write_text(
        "services:\n  main:\n    network_mode: none\n    working_dir: /app\n",
        encoding="utf-8",
    )
    tests = path / "tests"
    tests.mkdir()
    copyfile(Path(__file__).with_name("grade.py"), tests / "grade.py")
    (tests / "key.json").write_text(json.dumps(key, sort_keys=True), encoding="utf-8")
    (tests / "case.json").write_text(json.dumps(case, sort_keys=True), encoding="utf-8")
    (tests / "test.sh").write_text(
        "#!/bin/sh\nset -eu\npython -I /tests/grade.py\n", encoding="utf-8"
    )
    solution = path / "solution"
    solution.mkdir()
    best = key["policy"]
    answer = json.dumps(dict(action=best))
    (solution / "solve.sh").write_text(
        f"#!/bin/sh\nset -eu\necho '{answer}' > /app/answer.json\n",
        encoding="utf-8",
    )
