"""Generate public prompts, private verifier packages, or a single complete evaluation."""

import argparse
import json
import secrets
from pathlib import Path

from . import controls
from .cases import generate
from .grade import read_answer
from .harbor import export, prompt
from .report import summarize


def build(root, private):
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    visible = root / "prompts"
    visible.mkdir()
    records = []
    for case, key in generate(secrets.token_hex(32) if private else "public"):
        name = "asb-" + case["id"]
        (visible / f"{case['id']}.md").write_text(prompt(case))
        export(root / "tasks" / name, case, key)
        records.append([case, key])
    (root / "records.json").write_text(json.dumps(records, sort_keys=True))
    print(f"{len(records)} cases. Only {visible} is agent-facing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("baselines")
    create = commands.add_parser("build")
    create.add_argument("root", type=Path)
    create.add_argument("--private", action="store_true")
    grade = commands.add_parser("grade")
    grade.add_argument("root", type=Path)
    grade.add_argument("answers", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.root, args.private)
        return
    if args.command == "grade":
        records = json.loads((args.root / "records.json").read_text())
        if not args.answers.is_dir():
            parser.error("missing answer directory")
        result = summarize(records, lambda c: read_answer(args.answers / f"{c['id']}.json"))
    else:
        records = generate("public")
        result = {}
        for control in (controls.naive, controls.abstain, controls.policy):
            result[control.__name__] = summarize(records, lambda c, fn=control: {"action": fn(c)})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
