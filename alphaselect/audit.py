"""Multi-seed anti-shortcut and balance audit for AlphaSelectBench."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean

from .cases import ABSTAIN, DEFAULT_PAIRS_PER_FAMILY, FAMILIES, generate, utilities
from .controls import CONTROLS, naive
from .report import summarize


def run_audit(n_seeds: int = 200, *, pairs_per_family: int = DEFAULT_PAIRS_PER_FAMILY) -> dict:
    """Audit ``n_seeds`` private seeds for shortcut resistance, balance, and margins."""
    control_scores = {name: [] for name in CONTROLS}
    control_fam_scores = {name: {f: [] for f in FAMILIES} for name in CONTROLS}
    control_fam_correct = {name: {f: [] for f in FAMILIES} for name in CONTROLS}
    policy_paired_ok = 0
    policy_paired_total = 0

    ens_abstain = 0
    ens_total = 0
    ens_fee_rank_wins = Counter()
    ens_all_positive_pairs = 0
    disc_abstain = 0
    disc_total = 0
    cohort_naive_flips = 0
    cohort_pairs_total = 0
    scaling_naive_reversals = 0
    scaling_centered_reversals = 0
    scaling_total = 0
    min_margins = {f: float("inf") for f in FAMILIES}

    for s in range(n_seeds):
        pairs = generate(f"audit-seed-{s}", pairs_per_family=pairs_per_family)
        for name, fn in CONTROLS.items():
            rep = summarize(pairs, lambda c, f=fn: {"action": f(c)})
            control_scores[name].append(rep["overall"]["score"])
            for fam in FAMILIES:
                control_fam_scores[name][fam].append(rep["by_family"][fam]["score"])
                control_fam_correct[name][fam].append(rep["by_family"][fam]["correct"])
            if name == "policy":
                policy_paired_ok += rep["paired_correct"]
                policy_paired_total += rep["paired_total"]

        by_pair = defaultdict(list)
        for case, key in pairs:
            fam = case["family"]
            by_pair[key["pair"]].append((case, key))
            u_dev = utilities(case)
            ordered = sorted(u_dev.values(), reverse=True)
            if len(ordered) >= 2:
                min_margins[fam] = min(min_margins[fam], ordered[0] - ordered[1])

            if fam == "ensemble":
                ens_total += 1
                if key["policy"] == ABSTAIN:
                    ens_abstain += 1
                else:
                    fees = sorted(r["fee"] for r in case["candidates"])
                    win_fee = next(r["fee"] for r in case["candidates"] if r["id"] == key["policy"])
                    ens_fee_rank_wins[fees.index(win_fee)] += 1
            elif fam == "discovery":
                disc_total += 1
                if key["policy"] == ABSTAIN:
                    disc_abstain += 1
            elif fam == "scaling":
                scaling_total += 1
                if naive(case) != key["policy"]:
                    scaling_naive_reversals += 1
                mc = max(case["candidates"], key=lambda r: r["score"] - r["cohort_mean"])["id"]
                if mc != key["policy"]:
                    scaling_centered_reversals += 1

        for items in by_pair.values():
            a, _ = items[0]
            b, _ = items[1]
            if a["family"] == "cohort":
                cohort_pairs_total += 1
                if naive(a) != naive(b):
                    cohort_naive_flips += 1
            elif a["family"] == "ensemble":
                if all(
                    sum(x * y for x, y in zip(c["incumbent"], r["errors"], strict=True)) > 0
                    for c in (a, b)
                    for r in c["candidates"]
                ):
                    ens_all_positive_pairs += 1

    controls_summary = {}
    for name in CONTROLS:
        controls_summary[name] = {
            "mean_score": round(fmean(control_scores[name]), 6),
            "max_score": round(max(control_scores[name]), 6),
            "by_family": {
                fam: {
                    "mean_score": round(fmean(control_fam_scores[name][fam]), 6),
                    "mean_correct": round(fmean(control_fam_correct[name][fam]), 6),
                }
                for fam in FAMILIES
            },
        }

    diagnostics = {
        "ensemble_abstain_rate": round(ens_abstain / ens_total, 4),
        "ensemble_fee_rank_wins": dict(sorted(ens_fee_rank_wins.items())),
        "ensemble_all_positive_pairs_per_seed": round(ens_all_positive_pairs / n_seeds, 2),
        "discovery_abstain_rate": round(disc_abstain / disc_total, 4),
        "cohort_naive_flip_rate": round(cohort_naive_flips / cohort_pairs_total, 4),
        "scaling_naive_reversal_rate": round(scaling_naive_reversals / scaling_total, 4),
        "scaling_mean_centered_reversal_rate": round(scaling_centered_reversals / scaling_total, 4),
        "policy_paired_rate": round(policy_paired_ok / policy_paired_total, 6),
        "min_dev_margins": {f: round(v, 6) for f, v in min_margins.items()},
    }

    checks = {
        "policy_paired_perfect": policy_paired_ok == policy_paired_total,
        "policy_mean_score_ge_093": controls_summary["policy"]["mean_score"] >= 0.93,
        "cohort_heavier_stratum_le_075": (
            controls_summary["heavier_stratum"]["by_family"]["cohort"]["mean_score"] <= 0.75
        ),
        "scaling_mean_centered_le_070": (
            controls_summary["mean_centered"]["by_family"]["scaling"]["mean_score"] <= 0.70
        ),
        "ensemble_sign_flip_le_070": (
            controls_summary["sign_flip"]["by_family"]["ensemble"]["mean_score"] <= 0.70
        ),
        "discovery_high_trials_le_075": (
            controls_summary["high_trials_abstain"]["by_family"]["discovery"]["mean_score"] <= 0.75
        ),
        "combined_shortcut_le_070": controls_summary["combined_shortcut"]["mean_score"] <= 0.70,
        "ensemble_abstain_in_range": 0.10 <= diagnostics["ensemble_abstain_rate"] <= 0.40,
        "ensemble_highest_fee_wins": ens_fee_rank_wins.get(3, 0) > 0,
        "cohort_naive_flips_ge_060": diagnostics["cohort_naive_flip_rate"] >= 0.60,
    }

    return {
        "n_seeds": n_seeds,
        "pairs_per_family": pairs_per_family,
        "total_tasks_audited": n_seeds * len(FAMILIES) * pairs_per_family * 2,
        "passed": all(checks.values()),
        "checks": checks,
        "diagnostics": diagnostics,
        "controls": controls_summary,
    }
