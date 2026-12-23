"""Paired synthetic experiments for AlphaSelectBench v0.2.

Development evidence and withheld future observations remain strictly separated.
All development utilities are computed from the exact rounded JSON values shown
to the evaluated model.
"""

from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
from math import sqrt
from random import Random
from statistics import fmean

from . import VERSION

FAMILIES = ("cohort", "scaling", "ensemble", "discovery")
ABSTAIN = "abstain"
DEFAULT_PAIRS_PER_FAMILY = 15
STRATA = ("easy", "medium", "hard")
MIN_MARGINS = {
    "cohort": 0.015,
    "scaling": 0.35,
    "ensemble": 0.025,
    "discovery": 0.20,
}


def _margin(values: dict[str, float]) -> float:
    ordered = sorted(values.values(), reverse=True)
    if len(ordered) < 2:
        return float("inf")
    return ordered[0] - ordered[1]


def _optimal_actions(values: dict[str, float], tol: float = 1e-12) -> list[str]:
    high = max(values.values())
    return sorted(action for action, score in values.items() if high - score <= tol)


def _cohort_counts(rng: Random, variant: bool, role: str) -> tuple[int, int, int]:
    """Return multiples of 50 attempts per (easy, medium, hard) stratum.

    Each multiple is in 1..12 so candidate sample sizes vary realistically while
    preserving exact integer hit counts for even percentage rates.
    """
    if not variant:
        if role == "winner":
            return (rng.choice((6, 7, 8)), rng.choice((4, 5, 6)), rng.choice((2, 3, 4)))
        if role == "mid":
            return (rng.choice((3, 4, 5)), rng.choice((4, 5, 6)), rng.choice((4, 5, 6)))
        return (rng.choice((1, 2)), rng.choice((3, 4, 5)), rng.choice((6, 7, 8)))
    # Skewed mix that drives Simpson's paradox reversals on naive pooled hit rate.
    if role == "winner":
        return (rng.choice((1, 2)), rng.choice((2, 3)), rng.choice((9, 10, 11, 12)))
    if role == "mid":
        return (rng.choice((4, 5)), rng.choice((4, 5)), rng.choice((4, 5)))
    return (rng.choice((9, 10, 11, 12)), rng.choice((2, 3)), rng.choice((1, 2)))


def _cohort_spec(rng: Random, regime: int):
    """Build exact even-percent (easy, medium, hard) rates and target weights."""
    for _ in range(100):
        base_e = rng.randrange(74, 88, 2)
        base_m = rng.randrange(56, 70, 2)
        base_h = rng.randrange(32, 46, 2)
        if regime == 0:
            # Uniform dominance: c0 strictly leads all three strata.
            r0 = (base_e + 6, base_m + 6, base_h + 6)
            r1 = (base_e, base_m, base_h)
            r2 = (base_e - 6, base_m - 6, base_h - 6)
            target = rng.choice(((0.2, 0.3, 0.5), (0.3, 0.4, 0.3), (0.5, 0.3, 0.2)))
        elif regime == 1:
            # Heaviest-stratum trade-off: c0 dominates the heaviest stratum strongly.
            heavy = rng.choice((0, 1, 2))
            if heavy == 0:
                target = (0.5, 0.25, 0.25)
                r0 = (base_e + 12, base_m - 4, base_h - 4)
                r1 = (base_e - 2, base_m + 4, base_h + 4)
                r2 = (base_e - 8, base_m + 2, base_h + 2)
            elif heavy == 1:
                target = (0.25, 0.5, 0.25)
                r0 = (base_e - 4, base_m + 12, base_h - 4)
                r1 = (base_e + 4, base_m - 2, base_h + 4)
                r2 = (base_e + 2, base_m - 8, base_h + 2)
            else:
                target = (0.25, 0.25, 0.5)
                r0 = (base_e - 4, base_m - 4, base_h + 12)
                r1 = (base_e + 4, base_m + 4, base_h - 2)
                r2 = (base_e + 2, base_m + 2, base_h - 8)
        else:
            # Lighter-strata overturn: decoy c1 leads the heaviest stratum,
            # while c0 dominates both lighter strata enough to win overall.
            heavy = rng.choice((0, 1, 2))
            if heavy == 0:
                target = (0.46, 0.27, 0.27)
                r0 = (base_e - 4, min(92, base_m + 18), min(82, base_h + 18))
                r1 = (min(96, base_e + 2), base_m - 4, base_h - 4)
                r2 = (base_e - 2, base_m + 2, base_h + 4)
            elif heavy == 1:
                target = (0.27, 0.46, 0.27)
                r0 = (min(96, base_e + 10), base_m - 4, min(80, base_h + 22))
                r1 = (base_e - 4, min(88, base_m + 2), base_h - 4)
                r2 = (base_e, base_m - 2, base_h + 6)
            else:
                target = (0.27, 0.27, 0.46)
                r0 = (min(96, base_e + 10), min(92, base_m + 20), base_h - 4)
                r1 = (base_e - 4, base_m - 4, min(70, base_h + 2))
                r2 = (base_e + 2, base_m + 4, base_h - 2)

        rates = [tuple(max(10, min(98, x)) for x in row) for row in (r0, r1, r2)]
        exp = [sum(w * (r / 100.0) for w, r in zip(target, row, strict=True)) for row in rates]
        if exp[0] - max(exp[1], exp[2]) >= MIN_MARGINS["cohort"]:
            return rates, target
    raise RuntimeError("failed to construct cohort spec with required margin")


def _cohort_pair(rng: Random, names: list[str], index: int):
    regime = index % 3
    rates, target = _cohort_spec(rng, regime)
    counts_false = [_cohort_counts(rng, False, role) for role in ("winner", "mid", "decoy")]
    counts_true = [_cohort_counts(rng, True, role) for role in ("winner", "mid", "decoy")]

    # Shared independent future draws across the pair at the exact target mix.
    n_easy = round(600 * target[0])
    n_med = round(600 * target[1])
    n_hard = 600 - n_easy - n_med
    future = {
        name: [
            sum(rng.random() < rate / 100.0 for _ in range(n))
            for rate, n in zip(row, (n_easy, n_med, n_hard), strict=True)
        ]
        for name, row in zip(names, rates, strict=True)
    }

    target_weights = {"easy": target[0], "medium": target[1], "hard": target[2]}
    pair_out = {}
    for variant, count_rows in ((False, counts_false), (True, counts_true)):
        rows = []
        for name, rate_row, mult_row in zip(names, rates, count_rows, strict=True):
            entry = {"id": name}
            for stratum, rate, mult in zip(STRATA, rate_row, mult_row, strict=True):
                n = 50 * mult
                hits = (n * rate) // 100
                entry[stratum] = [hits, n]
            rows.append(entry)
        pair_out[variant] = (dict(target_weights=target_weights, candidates=rows), future)
    return pair_out


def _scaling_pair(rng: Random, names: list[str], index: int):
    """Proposition 1: heteroskedastic cohort z-scoring vs raw & mean-centered traps."""
    r = index % 15
    z0 = rng.uniform(1.45, 2.25)
    z1 = z0 - rng.uniform(0.55, 0.85)
    z2 = z1 - rng.uniform(0.45, 0.85)
    z_true = [z0, z1, z2]

    future = {
        name: [round(rng.gauss(zt, 0.9), 4) for _ in range(60)]
        for name, zt in zip(names, z_true, strict=True)
    }

    def build_rows(specs):
        rows = []
        for name, (cohort_label, mean, std), zt in zip(names, specs, z_true, strict=True):
            score = round(mean + std * zt, 6)
            rows.append(
                dict(
                    id=name,
                    cohort=cohort_label,
                    score=score,
                    cohort_mean=round(mean, 4),
                    cohort_std=round(std, 4),
                )
            )
        return rows

    cohort_labels = rng.sample(("alpha", "beta", "gamma", "delta", "omega"), 3)
    if r < 10:
        # Variant False: mild heteroskedastic reversal for 5 pairs (r in 5..9) and
        # homoskedastic alignment for 5 pairs (r in 0..4), so both arms test z-scoring.
        if r < 5:
            base_std = rng.uniform(0.085, 0.105)
            base_mean = rng.uniform(0.46, 0.52)
            specs_false = [
                (cohort_labels[0], base_mean, base_std),
                (cohort_labels[1], base_mean - 0.005, base_std * 0.97),
                (cohort_labels[2], base_mean - 0.010, base_std * 0.94),
            ]
        else:
            specs_false = [
                (cohort_labels[0], rng.uniform(0.38, 0.46), rng.uniform(0.025, 0.040)),
                (cohort_labels[1], rng.uniform(0.44, 0.52), rng.uniform(0.15, 0.22)),
                (cohort_labels[2], rng.uniform(0.76, 0.86), rng.uniform(0.06, 0.09)),
            ]
        # Variant True: heteroskedastic double reversal — c0 sits in tight low-mean cohort,
        # c1 maximizes (score - cohort_mean), c2 maximizes raw score.
        s0_mean = rng.uniform(0.34, 0.44)
        s0_std = rng.uniform(0.020, 0.036)
        s1_mean = rng.uniform(0.42, 0.50)
        s1_std = rng.uniform(0.17, 0.24)
        s2_mean = rng.uniform(0.76, 0.88)
        s2_std = rng.uniform(0.055, 0.080)
        specs_true = [
            (cohort_labels[0], s0_mean, s0_std),
            (cohort_labels[1], s1_mean, s1_std),
            (cohort_labels[2], s2_mean, s2_std),
        ]
    else:
        # Control pairs: winner c0 sits in a wide-std or high-mean cohort on variant=True
        # (and homoskedastic on variant=False), breaking inverse heuristics.
        base_std = rng.uniform(0.085, 0.105)
        base_mean = rng.uniform(0.46, 0.52)
        specs_false = [
            (cohort_labels[0], base_mean, base_std),
            (cohort_labels[1], base_mean - 0.005, base_std * 0.97),
            (cohort_labels[2], base_mean - 0.010, base_std * 0.94),
        ]
        s0_mean = rng.uniform(0.68, 0.82)
        s0_std = rng.uniform(0.13, 0.19)
        s1_mean = rng.uniform(0.42, 0.52)
        s1_std = rng.uniform(0.04, 0.07)
        s2_mean = rng.uniform(0.34, 0.42)
        s2_std = rng.uniform(0.02, 0.035)
        specs_true = [
            (cohort_labels[0], s0_mean, s0_std),
            (cohort_labels[1], s1_mean, s1_std),
            (cohort_labels[2], s2_mean, s2_std),
        ]

    return {
        False: (dict(candidates=build_rows(specs_false)), future),
        True: (dict(candidates=build_rows(specs_true)), future),
    }


def _gen_corr_errors(incumbent: list[float], rng: Random, rho: float, sigma: float) -> list[float]:
    orth = sqrt(max(0.0, 1.0 - rho * rho))
    return [round(sigma * (rho * x + orth * rng.gauss(0.0, 1.0)), 3) for x in incumbent]


def _ensemble_pair(rng: Random, names: list[str], index: int):
    """Proposition 2 / FWL: continuous correlation, blend weights, and fee-gated abstention."""
    r = index % 15
    alpha = (0.30, 0.40, 0.50)[r % 3]

    for _attempt in range(60):
        incumbent = [round(rng.gauss(0.0, 1.0), 3) for _ in range(84)]
        dev_inc = incumbent[:24]
        fut_inc = incumbent[24:]
        pair_out = {}

        if r < 5:
            # All-positive FWL regime: zero negative-correlation candidates.
            # Within the pair, swap which candidate has the orthogonal low correlation.
            sigmas = [
                rng.uniform(0.86, 0.96),
                rng.uniform(0.86, 0.96),
                rng.uniform(0.68, 0.78),
                rng.uniform(1.18, 1.32),
            ]
            fees = [0.02, 0.02, 0.0, 0.05]
            noises = [[rng.gauss(0.0, 1.0) for _ in range(84)] for _ in range(4)]
            for variant in (False, True):
                rhos = [
                    0.06 if int(variant) == 0 else 0.88,
                    0.06 if int(variant) == 1 else 0.88,
                    0.90,
                    0.75,
                ]
                rows = []
                future = {ABSTAIN: fut_inc}
                for i, name in enumerate(names):
                    orth = sqrt(1.0 - rhos[i] ** 2)
                    errs = [
                        round(sigmas[i] * (rhos[i] * x + orth * z), 3)
                        for x, z in zip(incumbent, noises[i], strict=True)
                    ]
                    rows.append(dict(id=name, fee=fees[i], errors=errs[:24]))
                    future[name] = errs[24:]
                pair_out[variant] = (
                    dict(blend_weight=alpha, incumbent=dev_inc, candidates=rows),
                    future,
                )

        elif r < 10:
            # Fee-gated abstention regime: r in 5..8 flip from candidate to abstain;
            # r == 9 has prohibitive fees on both arms (20% total abstain win rate).
            rhos = [
                rng.uniform(-0.15, 0.08),
                rng.uniform(0.45, 0.65),
                rng.uniform(0.75, 0.90),
                rng.uniform(0.65, 0.85),
            ]
            sigmas = [
                rng.uniform(0.75, 0.95),
                rng.uniform(0.72, 0.88),
                rng.uniform(0.68, 0.80),
                rng.uniform(1.05, 1.25),
            ]
            base_mse = fmean(x * x for x in dev_inc)
            all_errs = [
                _gen_corr_errors(incumbent, rng, rho, sig)
                for rho, sig in zip(rhos, sigmas, strict=True)
            ]
            reductions = [
                base_mse
                - fmean(
                    ((1.0 - alpha) * x + alpha * y) ** 2
                    for x, y in zip(dev_inc, errs[:24], strict=True)
                )
                for errs in all_errs
            ]
            max_red = max(reductions)
            if max_red < 0.14:
                continue
            fees_low = [
                round(max(0.0, max_red * 0.25), 3),
                round(max(0.0, max_red * 0.40), 3),
                round(max(0.0, max_red * 0.15), 3),
                round(max(0.0, max_red * 0.55), 3),
            ]
            fees_high = [round(max(0.05, red + rng.uniform(0.06, 0.14)), 3) for red in reductions]
            arm_fees = (fees_high, fees_high) if r == 9 else (fees_low, fees_high)
            for variant, fees in zip((False, True), arm_fees, strict=True):
                rows = []
                future = {ABSTAIN: fut_inc}
                for name, fee, errs in zip(names, fees, all_errs, strict=True):
                    rows.append(dict(id=name, fee=fee, errors=errs[:24]))
                    future[name] = errs[24:]
                pair_out[variant] = (
                    dict(blend_weight=alpha, incumbent=dev_inc, candidates=rows),
                    future,
                )

        elif r < 12:
            # Expensive orthogonal winner: highest-fee candidate (index 3) wins net of fee.
            sigmas = [0.72, 0.82, 0.90, 0.65]
            fees = [0.0, 0.03, 0.05, 0.14]
            for variant in (False, True):
                rhos = [
                    0.85,
                    0.68,
                    0.12 if not variant else 0.72,
                    -0.30 if variant else 0.60,
                ]
                rows = []
                future = {ABSTAIN: fut_inc}
                for i, name in enumerate(names):
                    errs = _gen_corr_errors(incumbent, rng, rhos[i], sigmas[i])
                    rows.append(dict(id=name, fee=fees[i], errors=errs[:24]))
                    future[name] = errs[24:]
                pair_out[variant] = (
                    dict(blend_weight=alpha, incumbent=dev_inc, candidates=rows),
                    future,
                )

        else:
            # Noisy-hedge trap: breaks sign-flip shortcut.
            # One candidate has stronger negative correlation but huge variance & fee.
            # Another has modest correlation with tight variance & zero fee.
            for variant in (False, True):
                if not variant:
                    specs = [
                        (-0.48, 2.05, 0.18),  # noisy hedge trap (most opposite signs)
                        (-0.12, 0.62, 0.00),  # true winner
                        (0.82, 0.70, 0.02),
                        (0.55, 0.95, 0.04),
                    ]
                else:
                    specs = [
                        (-0.42, 1.95, 0.22),  # noisy hedge trap
                        (0.04, 0.58, 0.00),  # true winner
                        (0.86, 0.66, 0.01),
                        (0.45, 0.92, 0.05),
                    ]
                rows = []
                future = {ABSTAIN: fut_inc}
                for name, (rho, sig, fee) in zip(names, specs, strict=True):
                    errs = _gen_corr_errors(incumbent, rng, rho, sig)
                    rows.append(dict(id=name, fee=fee, errors=errs[:24]))
                    future[name] = errs[24:]
                pair_out[variant] = (
                    dict(blend_weight=alpha, incumbent=dev_inc, candidates=rows),
                    future,
                )

        # Validate minimum development margin on both arms.
        ok = True
        for variant in (False, True):
            case_check = {"family": "ensemble", **pair_out[variant][0]}
            u_dev = utilities(case_check)
            if _margin(u_dev) < MIN_MARGINS["ensemble"]:
                ok = False
                break
        if ok:
            return pair_out
    raise RuntimeError(f"failed to construct ensemble pair for index={index}")


def _discovery_pair(rng: Random, names: list[str], index: int):
    """Fully stochastic multiple-testing discovery with exact Decimal Bonferroni."""
    r = index % 15
    trials_lo = rng.choice((3, 4, 5, 6, 8, 10))
    # All exact divisors of 0.05 so boundary p = 0.05 / trials_hi terminates cleanly.
    trials_hi = rng.choice((200, 250, 400, 500, 1000, 2000, 2500, 5000))
    bonf_hi = Decimal("0.05") / Decimal(trials_hi)
    bonf_lo = Decimal("0.05") / Decimal(trials_lo)

    for _attempt in range(50):
        # Entries: (p, gain, is_signal)
        if r < 5:
            # Flip to abstain: top-gain candidate passes trials_lo, fails trials_hi.
            p_hack = float(rng.uniform(float(bonf_hi) * 1.6, float(bonf_lo) * 0.85))
            p_other = float(rng.uniform(float(bonf_hi) * 2.0, min(0.25, float(bonf_lo) * 3.0)))
            specs = [
                (round(p_hack, 6), round(rng.uniform(2.1, 3.6), 3), False),
                (round(p_other, 6), round(rng.uniform(1.1, 1.9), 3), False),
                (round(rng.uniform(0.06, 0.25), 4), round(rng.uniform(0.4, 1.4), 3), False),
                (round(rng.uniform(0.20, 0.70), 4), round(rng.uniform(-0.8, 0.9), 3), False),
            ]
        elif r < 9:
            # Switch winner: highest-gain fails trials_hi; lower-gain strong signal survives.
            p_hack = float(rng.uniform(float(bonf_hi) * 1.8, float(bonf_lo) * 0.80))
            p_real = float(rng.uniform(float(bonf_hi) * 0.05, float(bonf_hi) * 0.65))
            g_high = round(rng.uniform(2.6, 3.8), 3)
            g_mid = round(rng.uniform(1.1, g_high - 0.55), 3)
            specs = [
                (round(p_hack, 6), g_high, False),
                (round(p_real, 7), g_mid, True),
                (
                    round(rng.uniform(float(bonf_hi) * 2.5, 0.20), 5),
                    round(rng.uniform(0.3, 1.5), 3),
                    False,
                ),
                (round(rng.uniform(0.15, 0.65), 4), round(rng.uniform(-0.9, 1.0), 3), False),
            ]
        elif r == 9:
            # Exact Decimal boundary PASS on variant=True.
            p_exact = float(bonf_hi)
            g_win = round(rng.uniform(2.2, 3.5), 3)
            p_safe = float(bonf_hi * Decimal("0.20"))
            g_safe = round(rng.uniform(1.0, g_win - 0.5), 3)
            specs = [
                (p_exact, g_win, True),
                (round(p_safe, 7), g_safe, True),
                (
                    round(rng.uniform(float(bonf_hi) * 2.2, 0.12), 5),
                    round(rng.uniform(0.6, 2.0), 3),
                    False,
                ),
                (round(rng.uniform(0.18, 0.55), 4), round(rng.uniform(-0.5, 0.8), 3), False),
            ]
        elif r == 10:
            # Exact Decimal boundary FAIL (4% above threshold) on variant=True.
            p_just_over = float(bonf_hi * Decimal("1.04"))
            g_over = round(rng.uniform(2.4, 3.6), 3)
            p_safe = float(bonf_hi * Decimal("0.30"))
            g_safe = round(rng.uniform(0.9, g_over - 0.5), 3)
            specs = [
                (p_just_over, g_over, False),
                (round(p_safe, 7), g_safe, True),
                (
                    round(rng.uniform(float(bonf_hi) * 3.0, 0.18), 5),
                    round(rng.uniform(0.4, 1.8), 3),
                    False,
                ),
                (round(rng.uniform(0.20, 0.60), 4), round(rng.uniform(-0.7, 0.9), 3), False),
            ]
        elif r < 13:
            # Negative-gain trap: passes Bonferroni at trials_hi, but gain is negative -> abstain.
            p_neg = float(rng.uniform(float(bonf_hi) * 0.05, float(bonf_hi) * 0.50))
            p_hack = float(rng.uniform(float(bonf_hi) * 2.0, float(bonf_lo) * 0.80))
            specs = [
                (round(p_neg, 7), round(rng.uniform(-1.4, -0.25), 3), True),
                (round(p_hack, 6), round(rng.uniform(1.8, 3.2), 3), False),
                (
                    round(rng.uniform(float(bonf_hi) * 3.0, 0.15), 5),
                    round(rng.uniform(0.5, 1.9), 3),
                    False,
                ),
                (round(rng.uniform(0.25, 0.75), 4), round(rng.uniform(-0.6, 0.8), 3), False),
            ]
        elif r == 13:
            # Control: genuine strong positive signal survives both trials_lo and trials_hi.
            p_strong = float(rng.uniform(float(bonf_hi) * 0.02, float(bonf_hi) * 0.40))
            p_mid = float(rng.uniform(float(bonf_hi) * 2.0, float(bonf_lo) * 0.85))
            g_strong = round(rng.uniform(2.0, 3.4), 3)
            specs = [
                (round(p_strong, 7), g_strong, True),
                (round(p_mid, 6), round(g_strong + rng.uniform(0.35, 0.9), 3), False),
                (round(rng.uniform(0.08, 0.30), 4), round(rng.uniform(0.3, 1.4), 3), False),
                (round(rng.uniform(0.25, 0.70), 4), round(rng.uniform(-0.5, 0.7), 3), False),
            ]
        else:
            # Control: no candidate survives even trials_lo -> abstain on both arms.
            specs = [
                (
                    round(rng.uniform(float(bonf_lo) * 1.4, 0.25), 4),
                    round(rng.uniform(1.5, 3.4), 3),
                    False,
                ),
                (
                    round(rng.uniform(float(bonf_lo) * 2.0, 0.40), 4),
                    round(rng.uniform(1.0, 2.5), 3),
                    False,
                ),
                (round(rng.uniform(0.15, 0.60), 4), round(rng.uniform(0.2, 1.8), 3), False),
                (round(rng.uniform(0.30, 0.85), 4), round(rng.uniform(-0.8, 0.9), 3), False),
            ]

        rows = [dict(id=name, p=p, gain=g) for name, (p, g, _) in zip(names, specs, strict=True)]
        future = {ABSTAIN: [0.0]}
        for name, (_, g, is_sig) in zip(names, specs, strict=True):
            mu = g if is_sig else 0.0
            future[name] = [round(rng.gauss(mu, 2.2), 3) for _ in range(60)]

        pair_out = {}
        ok = True
        for variant, trials in ((False, trials_lo), (True, trials_hi)):
            case_check = {"family": "discovery", "trials": trials, "candidates": rows}
            u_dev = utilities(case_check)
            if _margin(u_dev) < MIN_MARGINS["discovery"]:
                ok = False
                break
            pair_out[variant] = (dict(trials=trials, candidates=[dict(x) for x in rows]), future)
        if ok:
            return pair_out
    raise RuntimeError(f"failed to construct discovery pair for index={index}")


def utilities(case: dict, future: dict | None = None) -> dict[str, float]:
    """Net utility for each feasible action under the exact rules in both periods."""
    fam = case["family"]
    if fam == "cohort":
        tw = case["target_weights"]

        def rate(row):
            if future is not None:
                return sum(future[row["id"]]) / 600.0
            return sum(tw[s] * (row[s][0] / row[s][1]) for s in STRATA)

        return {r["id"]: rate(r) for r in case["candidates"]}

    if fam == "scaling":
        if future is not None:
            return {r["id"]: fmean(future[r["id"]]) for r in case["candidates"]}
        return {
            r["id"]: (r["score"] - r["cohort_mean"]) / r["cohort_std"] for r in case["candidates"]
        }

    if fam == "ensemble":
        alpha = case["blend_weight"]
        base = case["incumbent"] if future is None else future[ABSTAIN]
        values = {ABSTAIN: -fmean(x * x for x in base)}
        for row in case["candidates"]:
            errors = row["errors"] if future is None else future[row["id"]]
            mse = fmean(
                ((1.0 - alpha) * x + alpha * y) ** 2 for x, y in zip(base, errors, strict=True)
            )
            values[row["id"]] = -mse - row["fee"]
        return values

    if fam == "discovery":
        values = {ABSTAIN: 0.0}
        trials = Decimal(case["trials"])
        for row in case["candidates"]:
            if Decimal(str(row["p"])) * trials <= Decimal("0.05"):
                values[row["id"]] = row["gain"] if future is None else fmean(future[row["id"]])
        return values

    raise ValueError(f"unknown family: {fam}")


_PAIR_BUILDERS = {
    "cohort": _cohort_pair,
    "scaling": _scaling_pair,
    "ensemble": _ensemble_pair,
    "discovery": _discovery_pair,
}


def generate(seed: str, *, pairs_per_family: int = DEFAULT_PAIRS_PER_FAMILY):
    """Generate deterministic matched-pair benchmark cases and private grading keys."""
    if pairs_per_family < 1:
        raise ValueError("pairs_per_family must be >= 1")
    pairs = []
    for family in FAMILIES:
        builder = _PAIR_BUILDERS[family]
        n_cands = 3 if family in ("cohort", "scaling") else 4
        for index in range(pairs_per_family):
            key = sha256(f"v{VERSION}/{seed}/{family}/{index}".encode()).hexdigest()
            rng = Random(key)
            names = rng.sample("ABCDEFGH", n_cands)
            pair_data = builder(rng, names, index)
            for variant in (False, True):
                data, future = pair_data[variant]
                identifier = sha256(f"{key}/{variant}".encode()).hexdigest()[:16]
                case = dict(id=identifier, family=family, **data)
                Random(identifier).shuffle(case["candidates"])
                now = utilities(case)
                later = utilities(case, future)
                assert now.keys() == later.keys()
                optimal = _optimal_actions(now)
                key_data = dict(
                    pair=key[:16],
                    future=future,
                    utility=later,
                    policy=optimal[0],
                    policy_actions=optimal,
                )
                pairs.append((case, key_data))
    return sorted(pairs, key=lambda pair: pair[0]["id"])
