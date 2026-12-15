# AlphaSelectBench · Quant Challenges

Can a model choose a useful predictor when historical scores come from different populations? The [Alpha Selection Paradox paper](https://github.com/KonstantinRogozhkin/alpha-selection-paradox) motivates this question. This independent, synthetic pilot tests a decision on development evidence and measures its consequence on held-out observations. It contains no tournament submissions or live returns.

## Pilot v0.1

Each family has five matched pairs. The model sees one prompt at a time, with no memory between tasks.

| Family | Decision | What changes within a pair |
|---|---|---|
| [Cohorts](examples/cohort.md) | Choose for the target mix of easy and hard cases. | Historical counts shift while conditional hit rates stay fixed. Three pairs have uniform dominance, two have a trade-off. |
| [Ensembles](examples/ensemble.md) | Blend one candidate with the incumbent or keep the incumbent. | Alignment of signed errors changes at fixed standalone MSE. Fees apply after blending. |
| [Discovery](examples/discovery.md) | Apply a Bonferroni gate, then maximize positive gain or abstain. | The number of attempted hypotheses changes. The displayed p-values are scenario inputs. |

### Reproduce locally

Use Python 3.11 or newer. The generator, controls and local verifier use the standard library. Set `PYTHON=python3.12` for Make if needed.

```sh
make test
make baselines
make pilot
# Optional Docker integration with uv and Harbor 0.28.0
make oracle
```

The public seed is **public**. Reuse the same Python version for byte comparisons (tested on 3.12). The builder refuses to overwrite a run. The Docker Compose task disables networking and runs a fresh verifier with only the answer passed as an artifact. Use Harbor's Docker backend for this configuration. The reference solution tests the grading path and uses the development answer. It can earn less than one.

### Run a blind evaluation

```sh
python3 -m alphaselect build runs/round-01 --private
# Provide the contents of prompts/ only. Save each response as answers/<id>.json.
python3 -m alphaselect grade runs/round-01 answers
```

Keep the run directory outside the model's accessible filesystem. Only copy individual prompts into a fresh session. Keep records.json, solutions, tests, run logs and seeds private. The private option draws fresh entropy and saves the complete evaluation records for replay. It changes instances within the same templates. Public prompts and scores cannot establish generalization to a new distribution.

A response is a single JSON object such as `{"action":"B"}` or `{"action":"abstain"}`. No explanations or extra fields. Missing, oversized, malformed and infeasible actions receive zero. Declining a mandatory cohort choice is infeasible. A discovery action is eligible only if its p-value times **all** trials is at most 0.05.

### Scoring

For feasible actions the reward is half exact agreement with the stated development rule and half normalized future utility. Future utility is accuracy on 600 new trials, negative net MSE on 60 later dates or mean gain on 60 held-out observations. The comparator sees the future under the same eligibility and cost constraints. With feasible utilities from L to H, regret is `(H - U) / (H - L)` or zero in a tie. Reward is `(correct + 1 - regret) / 2`. Invalid actions count as unit regret. An oracle comparison does not identify the best real-world strategy.

All 30 tasks count equally. The report includes each family, feasibility, policy accuracy, average regret and number of pairs solved on both arms. The descriptive 95% interval resamples five whole pairs per family with replacement, 2,000 times. With only 15 pairs, estimates are exploratory. For comparisons, freeze the task manifest, model snapshot, prompts, tools and budgets before any answers. Retain failed attempts and report every repeat separately. A proposed first comparison uses five model families and three repeats per task.

| Public control | Score | Rule accuracy | Pairs correct |
|---|---:|---:|---:|
| Naive pooled, standalone or highest gain | 0.5321 | 50% | 1/15 |
| Always abstain | 0.2191 | 13.3% | 1/15 |
| Development rule | 0.9833 | 100% | 15/15 |

These are deterministic controls. No model ranking, financial performance, or affiliation with Kaggle is implied. See the [full control report](examples/controls.json) and [Harbor verification format](https://docs.harborframework.com/tasks/separate-verifier).

## Response format check

A small model may copy a format example even when it can name a real candidate. We ran the 30 public tasks with three sampled responses each using [SmolLM2-360M-Instruct, MLX 6-bit](https://huggingface.co/mlx-community/SmolLM2-360M-Instruct-6bit/tree/642affd1f9e387d1b56c745894afc83795aebe1d). The first instruction used a literal JSON example. After observing how often the model copied the placeholder, we tried describing the output in words. Both arms used direct chat without tools and identical per-task seeds. The Harbor file tasks above remain frozen.

| Wording | Attempts | Invalid format | Literal ID | Feasible | Correct | Score |
|---|---:|---:|---:|---:|---:|---:|
| JSON example | 90 | 1 | 84 | 5 | 3 | 0.0365 |
| Written description | 90 | 26 | 0 | 57 | 19 | 0.2444 |

The second wording produced more feasible actions and more formatting errors. This post-hoc check measures sensitivity in one small model. The 90 replies per arm share 30 tasks. They do not support a general model ranking. Report format compliance and feasibility separately from decision accuracy. Test future prompt changes on fresh tasks and models.

Rescore the [action record](examples/format-check.json) offline with `python3 -m alphaselect.format_check`. Each array follows seed order 111, 222, 333. A null means there was no single string action in a valid response. Every attempt counts. Neither weights nor credentials are needed for replay.

For a new local generation on Apple silicon, use the linked snapshot in a separate environment with Python 3.11, mlx 0.31.0, mlx-lm 0.30.5 and transformers 5.0.0rc3. Run `HF_HUB_OFFLINE=1 python3 -m alphaselect.format_check --weights /path/to/local/snapshot`. Each prompt uses the tokenizer chat template, temperature 0.2, at most 48 new tokens and a fresh seed equal to 100 times the repeat seed plus the zero-based task index. Generation may vary across hardware or library versions. No response is repaired or retried.
