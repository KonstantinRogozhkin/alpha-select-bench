"""Write a Harbor 1.4 task package. Only the instruction is supplied to the agent."""

import json
from pathlib import Path
from shutil import copyfile

PROMPTS = {
    "cohort": "Choose one model to maximize expected accuracy. Each stratum gives "
    "[hits, attempts]. Use observed conditional hit rates without smoothing. "
    "The future easy fraction is easy_weight. The rest will be hard. No abstention.",
    "ensemble": "Choose one candidate to blend 50:50 with the incumbent, or abstain "
    "to retain the incumbent alone at zero fee. Minimize mean squared error "
    "of the blended signed errors plus the candidate's fixed fee. "
    "Each vector is aligned by date. Use the empirical development distribution.",
    "discovery": "Choose the highest positive validation gain among eligible candidates, "
    "or abstain for zero. Apply Bonferroni family-wise error control at 5% "
    "to the full trials count, including unreported trials. Boundary passes.",
}
IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
CONFIG = """schema_version = "1.4"
artifacts = [{{ source = "/app/answer.json", destination = "answer.json" }}]

[task]
name = "quant-challenges/{name}"
version = "0.1.0"

[agent]
timeout_sec = 180.0

[verifier]
timeout_sec = 30.0
environment_mode = "separate"

[environment]
docker_image = "{image}"
workdir = "/app"
"""


def prompt(case):
    return (
        PROMPTS[case["family"]] + '\n\nWrite only {"action":"ID"} to /app/answer.json. '
        'Use the exact candidate ID or "abstain" where allowed. Maximum 1024 UTF-8 bytes. '
        "Invalid or infeasible choices earn zero. Equal credit goes to the stated "
        "development rule and to normalized performance on withheld future observations."
        "\n\n" + json.dumps(case, sort_keys=True) + "\n"
    )


def export(path, case, key):
    path.mkdir(parents=True, exist_ok=False)
    (path / "instruction.md").write_text(prompt(case))
    (path / "task.toml").write_text(CONFIG.format(name=path.name, image=IMAGE))
    (path / "environment").mkdir()
    (path / "environment" / "docker-compose.yaml").write_text(
        "services:\n  main:\n    network_mode: none\n    working_dir: /app\n"
    )
    tests = path / "tests"
    tests.mkdir()
    copyfile(Path(__file__).with_name("grade.py"), tests / "grade.py")
    (tests / "key.json").write_text(json.dumps(key))
    (tests / "test.sh").write_text("#!/bin/sh\nset -eu\npython -I /tests/grade.py\n")
    solution = path / "solution"
    solution.mkdir()
    # The prescribed development action maximizes the composite (possibly tied).
    best = key["policy"]
    answer = json.dumps(dict(action=best))
    (solution / "solve.sh").write_text(f"#!/bin/sh\nset -eu\necho '{answer}' > /app/answer.json\n")
