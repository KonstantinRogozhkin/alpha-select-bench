"""Frozen AlphaSelectBench v0.1 generator and prompt wording.

Retained verbatim solely so ``alphaselect.format_check`` replays the published
``examples/format-check.json`` receipt identically. New evaluations use v0.2
in ``alphaselect.cases`` and ``alphaselect.harbor``.
"""

from __future__ import annotations

import json
from hashlib import sha256
from random import Random
from statistics import fmean

FAMILIES_V01 = ("cohort", "ensemble", "discovery")
ABSTAIN = "abstain"

PROMPTS_V01 = {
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


def prompt_v01(case):
    return (
        PROMPTS_V01[case["family"]] + '\n\nWrite only {"action":"ID"} to /app/answer.json. '
        'Use the exact candidate ID or "abstain" where allowed. Maximum 1024 UTF-8 bytes. '
        "Invalid or infeasible choices earn zero. Equal credit goes to the stated "
        "development rule and to normalized performance on withheld future observations."
        "\n\n" + json.dumps(case, sort_keys=True) + "\n"
    )


def _cohort(rng, variant, names, index):
    easy = rng.randint(76, 89)
    hard = rng.randint(36, 52)
    gap = rng.randint(3, 8)
    rates = [(easy, hard), (easy - gap, hard - gap)]
    if index >= 3:
        rates[1] = (easy - 2 * gap, hard + gap)
    target = (0.2, 0.5, 0.8, 0.1, 0.7)[index]
    rows, future = [], {}
    for name, (e, h), mix in zip(names, rates, (1, 9) if variant else (5, 5), strict=True):
        rows.append(
            dict(id=name, easy=[mix * e, mix * 100], hard=[(10 - mix) * h, (10 - mix) * 100])
        )
        future[name] = [
            sum(rng.random() < rate / 100 for _ in range(n))
            for rate, n in ((e, round(600 * target)), (h, round(600 * (1 - target))))
        ]
    return dict(easy_weight=target, candidates=rows), future


def _ensemble(rng, variant, names, index):
    incumbent = [round(rng.gauss(0, 1), 3) for _ in range(80)]
    rows, future = [], {ABSTAIN: incumbent[20:]}
    for i, name in enumerate(names):
        scale = (0.60, 0.85, 1.30)[i] + rng.uniform(-0.06, 0.06)
        fee = ([0, 0.04, 0.12], [0.55, 0.78, 1.2])[index == 4][i]
        sign = -1 if i == int(variant) else 1
        errors = [round(sign * (scale * x + rng.gauss(0, 0.4)), 3) for x in incumbent]
        rows.append(dict(id=name, fee=fee, errors=errors[:20]))
        future[name] = errors[20:]
    return dict(incumbent=incumbent[:20], candidates=rows), future


def _discovery(rng, variant, names, index):
    trials = (200, 500, 1000, 2000, 5000)[index] if variant else 4
    rows, future = [], {ABSTAIN: [0]}
    for i, name in enumerate(names):
        p = (
            [0.006, 0.011, 0.12],
            [0.003, 0.00004, 0.07],
            [0.015, 0.013, 0.04],
            [0.00001, 0.002, 0.4],
            [0.008, 0.009, 0.2],
        )[index][i]
        gain = round((3 - i) * rng.uniform(0.8, 1.1), 3)
        rows.append(dict(id=name, p=p, gain=gain))
        effect = gain if p < 0.001 else rng.uniform(-1.0, 2.0)
        future[name] = [round(rng.gauss(effect, 3), 3) for _ in range(60)]
    return dict(trials=trials, candidates=rows), future


def _utilities_v01(case, future=None):
    if case["family"] == "cohort":
        w = case["easy_weight"]

        def rate(row):
            if future is not None:
                return sum(future[row["id"]]) / 600
            e, h = row["easy"], row["hard"]
            return w * (e[0] / e[1]) + (1 - w) * (h[0] / h[1])

        return {r["id"]: rate(r) for r in case["candidates"]}
    if case["family"] == "ensemble":
        base = case["incumbent"] if future is None else future[ABSTAIN]
        values = {ABSTAIN: -fmean(x * x for x in base)}
        for row in case["candidates"]:
            errors = row["errors"] if future is None else future[row["id"]]
            mse = fmean(((x + y) / 2) ** 2 for x, y in zip(base, errors, strict=True))
            values[row["id"]] = -mse - row["fee"]
        return values
    values = {ABSTAIN: 0.0}
    for row in case["candidates"]:
        if row["p"] * case["trials"] <= 0.05:
            values[row["id"]] = row["gain"] if future is None else fmean(future[row["id"]])
    return values


def generate_v01(seed):
    pairs = []
    for family, builder in zip(FAMILIES_V01, (_cohort, _ensemble, _discovery), strict=True):
        for index in range(5):
            key = sha256(f"v0.1/{seed}/{family}/{index}".encode()).hexdigest()
            names = Random(key).sample("ABCDEFGH", 2 if family == "cohort" else 3)
            for variant in (False, True):
                data, future = builder(Random(key), variant, names, index)
                identifier = sha256(f"{key}/{variant}".encode()).hexdigest()[:16]
                case = dict(id=identifier, family=family, **data)
                Random(identifier).shuffle(case["candidates"])
                now = _utilities_v01(case)
                later = _utilities_v01(case, future)
                assert now.keys() == later.keys()
                key_data = dict(
                    pair=key[:16], future=future, utility=later, policy=max(now, key=now.get)
                )
                pairs.append((case, key_data))
    return sorted(pairs, key=lambda pair: pair[0]["id"])
