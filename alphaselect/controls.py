"""Reference decisions using only the public record."""

from statistics import fmean

from .cases import ABSTAIN, utilities


def naive(case):
    def standalone(row):
        if case["family"] == "cohort":
            e, h = row["easy"], row["hard"]
            return (e[0] + h[0]) / (e[1] + h[1])
        if case["family"] == "ensemble":
            return -fmean(x * x for x in row["errors"])
        return row["gain"]

    return max(case["candidates"], key=standalone)["id"]


def policy(case):
    scores = utilities(case)
    return max(scores, key=scores.get)


def abstain(case):
    return ABSTAIN
