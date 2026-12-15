"""Paired synthetic experiments. Development information and future outcomes stay separate."""

from __future__ import annotations

from hashlib import sha256
from random import Random
from statistics import fmean

FAMILIES = ("cohort", "ensemble", "discovery")
ABSTAIN = "abstain"


def cohort(rng, variant, names, index):
    # Same conditional rates within a pair. Only the mix of past observations changes.
    easy = rng.randint(76, 89)
    hard = rng.randint(36, 52)
    gap = rng.randint(3, 8)
    rates = [(easy, hard), (easy - gap, hard - gap)]
    if index >= 3:  # real trade-off between strata
        rates[1] = (easy - 2 * gap, hard + gap)
    target = (0.2, 0.5, 0.8, 0.1, 0.7)[index]
    rows, future = [], {}
    for name, (e, h), mix in zip(names, rates, (1, 9) if variant else (5, 5), strict=True):
        rows.append(
            dict(id=name, easy=[mix * e, mix * 100], hard=[(10 - mix) * h, (10 - mix) * 100])
        )
        # Independent future draws at the specified fixed composition, grouped by stratum.
        future[name] = [
            sum(rng.random() < rate / 100 for _ in range(n))
            for rate, n in ((e, round(600 * target)), (h, round(600 * (1 - target))))
        ]
    return dict(easy_weight=target, candidates=rows), future


def ensemble(rng, variant, names, index):
    # Preserve standalone error magnitudes and change their alignment with the incumbent.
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


def discovery(rng, variant, names, index):
    # Trial count includes unreported searches. Same validation data for both arms.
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
        # Validation p-values are scenario inputs, not derived from the future samples.
        effect = gain if p < 0.001 else rng.uniform(-1.0, 2.0)
        future[name] = [round(rng.gauss(effect, 3), 3) for _ in range(60)]
    return dict(trials=trials, candidates=rows), future


def utilities(case, future=None):
    """Net utility for each feasible action under the same rules in both periods."""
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


def generate(seed):
    pairs = []
    for family, build in zip(FAMILIES, (cohort, ensemble, discovery), strict=True):
        for index in range(5):
            key = sha256(f"v0.1/{seed}/{family}/{index}".encode()).hexdigest()
            names = Random(key).sample("ABCDEFGH", 2 if family == "cohort" else 3)
            for variant in (False, True):
                data, future = build(Random(key), variant, names, index)
                identifier = sha256(f"{key}/{variant}".encode()).hexdigest()[:16]
                case = dict(id=identifier, family=family, **data)
                Random(identifier).shuffle(case["candidates"])
                now = utilities(case)
                later = utilities(case, future)
                assert now.keys() == later.keys()
                key_data = dict(
                    pair=key[:16], future=future, utility=later, policy=max(now, key=now.get)
                )
                pairs.append((case, key_data))
    return sorted(pairs, key=lambda pair: pair[0]["id"])
