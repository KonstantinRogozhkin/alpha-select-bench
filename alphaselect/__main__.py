"""CLI for AlphaSelectBench v0.2: build, baselines, audit, grade, and eval."""

from __future__ import annotations

import argparse
import json
import secrets
from hashlib import sha256
from pathlib import Path

from . import VERSION
from .audit import run_audit
from .cases import DEFAULT_PAIRS_PER_FAMILY, FAMILIES, generate
from .controls import CONTROLS
from .eval_runner import run_eval
from .grade import read_answer
from .harbor import TRACKS, export, prompt
from .report import summarize, summarize_repeats


def build(
    root: Path,
    private: bool,
    *,
    track: str = "explicit",
    pairs_per_family: int = DEFAULT_PAIRS_PER_FAMILY,
) -> dict:
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    visible = root / "prompts"
    visible.mkdir()
    records = []
    prompt_hashes = {}
    seed = secrets.token_hex(32) if private else "public"
    for case, key in generate(seed, pairs_per_family=pairs_per_family):
        name = "asb-" + case["id"]
        rendered = prompt(case, track=track, direct=False)
        (visible / f"{case['id']}.md").write_text(rendered, encoding="utf-8")
        prompt_hashes[case["id"]] = sha256(rendered.encode("utf-8")).hexdigest()
        export(root / "tasks" / name, case, key, track=track)
        records.append([case, key])

    records_text = json.dumps(records, sort_keys=True)
    (root / "records.json").write_text(records_text, encoding="utf-8")
    manifest = {
        "version": VERSION,
        "track": track,
        "private": bool(private),
        "pairs_per_family": pairs_per_family,
        "n_cases": len(records),
        "n_pairs": len(records) // 2,
        "families": list(FAMILIES),
        "records_sha256": sha256(records_text.encode("utf-8")).hexdigest(),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (visible / "manifest.json").write_text(
        json.dumps(
            {
                "version": VERSION,
                "track": track,
                "n_cases": len(records),
                "prompt_sha256": prompt_hashes,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(records)} cases ({track} track). Only {visible} is agent-facing.")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    bl = commands.add_parser("baselines", help="Run reference and adversarial shortcut controls.")
    bl.add_argument("--pairs-per-family", type=int, default=DEFAULT_PAIRS_PER_FAMILY)

    create = commands.add_parser("build", help="Generate Harbor tasks and prompts.")
    create.add_argument("root", type=Path)
    create.add_argument("--private", action="store_true")
    create.add_argument("--track", choices=TRACKS, default="explicit")
    create.add_argument("--pairs-per-family", type=int, default=DEFAULT_PAIRS_PER_FAMILY)

    grade = commands.add_parser("grade", help="Grade one or more repeat answer directories.")
    grade.add_argument("root", type=Path)
    grade.add_argument("answers", type=Path, nargs="+")

    aud = commands.add_parser("audit", help="Run multi-seed anti-shortcut and balance audit.")
    aud.add_argument("--seeds", type=int, default=200)
    aud.add_argument("--pairs-per-family", type=int, default=DEFAULT_PAIRS_PER_FAMILY)

    ev = commands.add_parser("eval", help="Evaluate an LLM provider via stdlib HTTP.")
    ev.add_argument("root", type=Path)
    ev.add_argument(
        "--provider", choices=("openai", "anthropic", "gemini", "ollama"), required=True
    )
    ev.add_argument("--model", required=True)
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--track", choices=TRACKS, default="explicit")
    ev.add_argument("--repeats", type=int, default=3)
    ev.add_argument("--temperature", type=float, default=0.0)
    ev.add_argument("--max-tokens", type=int, default=128)
    ev.add_argument("--base-url", default=None)

    args = parser.parse_args()
    if args.command == "build":
        build(args.root, args.private, track=args.track, pairs_per_family=args.pairs_per_family)
        return

    if args.command == "audit":
        result = run_audit(n_seeds=args.seeds, pairs_per_family=args.pairs_per_family)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["passed"]:
            raise SystemExit(1)
        return

    if args.command == "eval":
        result = run_eval(
            args.root,
            provider=args.provider,
            model=args.model,
            out_dir=args.out,
            track=args.track,
            repeats=args.repeats,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            base_url=args.base_url,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if args.command == "grade":
        records = json.loads((args.root / "records.json").read_text(encoding="utf-8"))
        for d in args.answers:
            if not d.is_dir():
                parser.error(f"missing answer directory: {d}")
        if len(args.answers) == 1:
            ans_dir = args.answers[0]
            result = summarize(records, lambda c, d=ans_dir: read_answer(d / f"{c['id']}.json"))
        else:
            result = summarize_repeats(
                records,
                [lambda c, d=ad: read_answer(d / f"{c['id']}.json") for ad in args.answers],
            )
    else:
        records = generate("public", pairs_per_family=args.pairs_per_family)
        result = {
            name: summarize(records, lambda c, fn=control: {"action": fn(c)})
            for name, control in CONTROLS.items()
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
