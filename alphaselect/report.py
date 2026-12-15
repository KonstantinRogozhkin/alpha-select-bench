"""Macro scores, paired diagnostics and cluster bootstrap for a single run."""

from collections import defaultdict
from random import Random
from statistics import fmean

from .cases import FAMILIES
from .grade import evaluate


def summarize(pairs, answer):
    scores = defaultdict(list)
    clusters = defaultdict(lambda: defaultdict(list))
    for case, key in pairs:
        record = evaluate(answer(case), key)
        family = case["family"]
        scores[family].append(record)
        clusters[family][key["pair"]].append(record)

    def means(rows):
        return {metric: round(fmean(r[metric] for r in rows), 6) for metric in rows[0]}

    rng = Random(1407)
    groups = [
        [fmean(r["score"] for r in group) for group in clusters[f].values()] for f in FAMILIES
    ]
    draws = sorted(fmean(fmean(rng.choices(g, k=len(g))) for g in groups) for _ in range(2000))
    all_records = [row for rows in scores.values() for row in rows]
    return dict(
        n=len(all_records),
        overall=means(all_records),
        by_family={f: means(scores[f]) for f in FAMILIES},
        paired_correct=sum(
            all(r["correct"] for r in group)
            for family in clusters.values()
            for group in family.values()
        ),
        ci95=[round(draws[i], 6) for i in (49, 1949)],
    )
