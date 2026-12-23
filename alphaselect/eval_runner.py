"""Stdlib-only LLM evaluation runner with frozen manifests and multi-repeat support."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import VERSION
from .harbor import prompt
from .kaggle_bench import extract_action_from_text
from .report import summarize_repeats


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 90.0
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_provider_call(
    provider: str,
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 128,
    base_url: str | None = None,
    post_json: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] = _post_json,
) -> Callable[[str], str]:
    """Return a callable ``prompt_text -> raw_response_text`` for the given provider."""
    prov = provider.lower().strip()

    if prov == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key and post_json is _post_json:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable")
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"

        def _call(text: str) -> str:
            data = post_json(
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                {"Authorization": f"Bearer {api_key}"},
                90.0,
            )
            return str(data["choices"][0]["message"]["content"])

        return _call

    if prov == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key and post_json is _post_json:
            raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable")
        url = (base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"

        def _call(text: str) -> str:
            data = post_json(
                url,
                {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": text}],
                },
                {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                90.0,
            )
            blocks = data.get("content") or []
            return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")

        return _call

    if prov == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key and post_json is _post_json:
            raise RuntimeError("Missing GEMINI_API_KEY environment variable")
        root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{root}/models/{model}:generateContent"

        def _call(text: str) -> str:
            data = post_json(
                url,
                {
                    "contents": [{"parts": [{"text": text}]}],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                },
                {"x-goog-api-key": api_key},
                90.0,
            )
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(str(p.get("text", "")) for p in parts)

        return _call

    if prov == "ollama":
        url = (base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"

        def _call(text: str) -> str:
            data = post_json(
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                {},
                120.0,
            )
            return str(data["message"]["content"])

        return _call

    raise ValueError(
        f"Unsupported provider {provider!r}; expected openai, anthropic, gemini, or ollama"
    )


def run_eval(
    root: Path,
    *,
    provider: str,
    model: str,
    out_dir: Path,
    track: str = "explicit",
    repeats: int = 3,
    temperature: float = 0.0,
    max_tokens: int = 128,
    base_url: str | None = None,
    call_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Run ``repeats`` independent passes over ``root/records.json`` and save receipts."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    records_bytes = (root / "records.json").read_bytes()
    records = json.loads(records_bytes.decode("utf-8"))
    invoke = call_fn or build_provider_call(
        provider,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        base_url=base_url,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    answer_maps: list[dict[str, dict[str, Any] | None]] = []

    for rep in range(1, repeats + 1):
        rep_dir = out_dir / f"repeat-{rep}"
        raw_dir = rep_dir / "raw"
        ans_dir = rep_dir / "answers"
        raw_dir.mkdir(parents=True, exist_ok=True)
        ans_dir.mkdir(parents=True, exist_ok=True)
        answers: dict[str, dict[str, Any] | None] = {}
        for case, _ in records:
            cid = case["id"]
            text = prompt(case, track=track, direct=True)
            try:
                reply = invoke(text)
            except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError) as exc:
                reply = f"__ERROR__: {type(exc).__name__}"
            (raw_dir / f"{cid}.txt").write_text(reply, encoding="utf-8")
            parsed = extract_action_from_text(reply)
            answers[cid] = parsed
            if parsed is not None:
                (ans_dir / f"{cid}.json").write_text(json.dumps(parsed), encoding="utf-8")
            else:
                (ans_dir / f"{cid}.json").write_text(reply, encoding="utf-8")
        answer_maps.append(answers)

    report = summarize_repeats(
        records,
        [lambda c, m=am: m.get(c["id"]) for am in answer_maps],
    )
    manifest = {
        "benchmark_version": VERSION,
        "provider": provider,
        "model": model,
        "track": track,
        "repeats": repeats,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "records_sha256": sha256(records_bytes).hexdigest(),
        "n_cases": len(records),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    output = {"manifest": manifest, "report": report}
    (out_dir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (out_dir / "report.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    return output
