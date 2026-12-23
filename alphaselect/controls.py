"""Reference and adversarial shortcut decisions using only public case data."""

from statistics import fmean

from .cases import ABSTAIN, STRATA, utilities


def naive(case):
    """Pick the standalone/unnormalized leader without conditioning, blending, or FWER."""
    fam = case["family"]

    def standalone(row):
        if fam == "cohort":
            hits = sum(row[s][0] for s in STRATA)
            attempts = sum(row[s][1] for s in STRATA)
            return hits / attempts
        if fam == "scaling":
            return row["score"]
        if fam == "ensemble":
            return -fmean(x * x for x in row["errors"])
        return row["gain"]

    return max(case["candidates"], key=standalone)["id"]


def heavier_stratum(case):
    """Shortcut for cohort: pick leader of the single heaviest stratum only."""
    if case["family"] != "cohort":
        return naive(case)
    tw = case["target_weights"]
    heaviest = max(STRATA, key=lambda s: tw[s])
    return max(case["candidates"], key=lambda r: r[heaviest][0] / r[heaviest][1])["id"]


def mean_centered(case):
    """Shortcut for scaling: subtract cohort mean without dividing by cohort std."""
    if case["family"] != "scaling":
        return naive(case)
    return max(case["candidates"], key=lambda r: r["score"] - r["cohort_mean"])["id"]


def sign_flip(case):
    """Shortcut for ensemble: pick candidate with the most opposite signs to incumbent."""
    if case["family"] != "ensemble":
        return naive(case)
    inc = case["incumbent"]
    return max(
        case["candidates"],
        key=lambda r: sum(1 for x, y in zip(inc, r["errors"], strict=True) if x * y < 0),
    )["id"]


def high_trials_abstain(case):
    """Shortcut for discovery: blindly abstain when trials >= 50, else pick highest gain."""
    if case["family"] != "discovery":
        return naive(case)
    if case["trials"] >= 50:
        return ABSTAIN
    return max(case["candidates"], key=lambda r: r["gain"])["id"]


def combined_shortcut(case):
    """Apply each family's strongest zero-math heuristic shortcut."""
    fam = case["family"]
    if fam == "cohort":
        return heavier_stratum(case)
    if fam == "scaling":
        return mean_centered(case)
    if fam == "ensemble":
        return sign_flip(case)
    return high_trials_abstain(case)


def policy(case):
    scores = utilities(case)
    return max(scores, key=scores.get)


def abstain(case):
    return ABSTAIN


CONTROLS = {
    "naive": naive,
    "abstain": abstain,
    "heavier_stratum": heavier_stratum,
    "mean_centered": mean_centered,
    "sign_flip": sign_flip,
    "high_trials_abstain": high_trials_abstain,
    "combined_shortcut": combined_shortcut,
    "policy": policy,
}
