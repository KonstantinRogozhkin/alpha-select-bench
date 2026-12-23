"""Macro scores, paired diagnostics, error taxonomy, and multi-repeat summaries."""

from collections import Counter, defaultdict
from random import Random
from statistics import fmean, pstdev

from .cases import FAMILIES
from .grade import evaluate


def _cluster_ci(clusters_by_family, *, seed=1407, draws=2000):
    rng = Random(seed)
    groups = [
        [fmean(r["score"] for r in group) for group in clusters_by_family[f].values()]
        for f in FAMILIES
        if clusters_by_family[f]
    ]
    samples = sorted(fmean(fmean(rng.choices(g, k=len(g))) for g in groups) for _ in range(draws))
    lo = samples[int(0.025 * draws) - 1]
    hi = samples[int(0.975 * draws) - 1]
    return [round(lo, 6), round(hi, 6)]


def summarize(pairs, answer):
    """Summarize one evaluation pass over ``pairs``."""
    scores = defaultdict(list)
    clusters = defaultdict(lambda: defaultdict(list))
    infeasible_counts = Counter()
    invalid_format = 0
    literal_placeholder = 0

    for case, key in pairs:
        record = evaluate(answer(case), key, case=case)
        family = case["family"]
        scores[family].append(record)
        clusters[family][key["pair"]].append(record)
        if not record["valid_format"]:
            invalid_format += 1
        if record["literal_placeholder"]:
            literal_placeholder += 1
        if record["infeasible_reason"] is not None:
            infeasible_counts[record["infeasible_reason"]] += 1

    numeric_metrics = ("score", "correct", "feasible", "valid_format", "regret")

    def means(rows):
        return {m: round(fmean(r[m] for r in rows), 6) for m in numeric_metrics}

    by_family = {}
    total_paired_correct = 0
    total_pairs = 0
    for f in FAMILIES:
        fam_clusters = clusters[f]
        n_pairs = len(fam_clusters)
        n_paired_ok = sum(all(r["correct"] for r in group) for group in fam_clusters.values())
        total_paired_correct += n_paired_ok
        total_pairs += n_pairs
        rng_f = Random(1407)
        pair_scores = [fmean(r["score"] for r in group) for group in fam_clusters.values()]
        fam_draws = sorted(
            fmean(rng_f.choices(pair_scores, k=len(pair_scores))) for _ in range(2000)
        )
        by_family[f] = {
            **means(scores[f]),
            "n": len(scores[f]),
            "paired_correct": n_paired_ok,
            "paired_total": n_pairs,
            "paired_rate": round(n_paired_ok / n_pairs, 6) if n_pairs else 0.0,
            "ci95": [round(fam_draws[49], 6), round(fam_draws[1949], 6)],
        }

    all_records = [row for f in FAMILIES for row in scores[f]]
    return dict(
        n=len(all_records),
        overall=means(all_records),
        by_family=by_family,
        paired_correct=total_paired_correct,
        paired_total=total_pairs,
        paired_rate=round(total_paired_correct / total_pairs, 6) if total_pairs else 0.0,
        ci95=_cluster_ci(clusters),
        errors=dict(
            invalid_format=invalid_format,
            literal_placeholder=literal_placeholder,
            infeasible_reasons=dict(sorted(infeasible_counts.items())),
        ),
    )


def summarize_repeats(pairs, answer_fns):
    """Aggregate multiple independent evaluation passes (e.g. 3 repeats per task)."""
    if not answer_fns:
        raise ValueError("answer_fns must be non-empty")
    per_repeat = [summarize(pairs, fn) for fn in answer_fns]
    scores = [rep["overall"]["score"] for rep in per_repeat]

    pass_any = 0
    pass_all = 0
    flips = 0
    for case, key in pairs:
        actions = []
        correct_flags = []
        for fn in answer_fns:
            ans = fn(case)
            ev = evaluate(ans, key, case=case)
            correct_flags.append(ev["correct"])
            actions.append(ans.get("action") if isinstance(ans, dict) else None)
        pass_any += any(correct_flags)
        pass_all += all(correct_flags)
        flips += len(set(actions)) > 1

    n = len(pairs)
    return dict(
        n_tasks=n,
        n_repeats=len(answer_fns),
        mean_score=round(fmean(scores), 6),
        std_score=round(pstdev(scores), 6) if len(scores) > 1 else 0.0,
        mean_correct=round(fmean(r["overall"]["correct"] for r in per_repeat), 6),
        mean_valid_format=round(fmean(r["overall"]["valid_format"] for r in per_repeat), 6),
        mean_feasible=round(fmean(r["overall"]["feasible"] for r in per_repeat), 6),
        pass_at_k=round(pass_any / n, 6) if n else 0.0,
        all_repeats_correct_rate=round(pass_all / n, 6) if n else 0.0,
        flip_rate=round(flips / n, 6) if n else 0.0,
        repeats=per_repeat,
    )
