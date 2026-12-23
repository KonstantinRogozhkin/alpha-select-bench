# AlphaSelectBench · Quant Challenges

Can an AI choose the right model when historical scores come from different populations, correlated ensembles, and undisclosed hypothesis searches? Motivated by [*The Alpha Selection Paradox*](https://github.com/KonstantinRogozhkin/alpha-selection-paradox), **AlphaSelectBench v0.2** ([interactive overview](https://quantchallenges.com/benchmarks/alpha-select-bench)) is a zero-dependency, contamination-resistant, Harbor- and Kaggle-Benchmarks-ready suite of **120 matched-pair tasks** (60 pairs across 4 families) with isolated Docker verification and a 200-seed anti-shortcut audit.

It contains no tournament submissions or live returns.

## What Changed in v0.2

- **4 families, 120 tasks (60 matched pairs)** — expanded from the 30-task v0.1 pilot and added **`scaling`** (Proposition 1: heteroskedastic within-cohort z-scoring vs. mean-centering and raw-score traps).
- **Closed zero-math shortcuts** — verified over **200 private seeds (24,000 tasks)** in [`examples/audit.json`](examples/audit.json):
  - `cohort` now uses 3 strata (`easy`, `medium`, `hard`), non-round sample sizes, and lighter-strata overturn pairs so picking the heaviest stratum drops from `1.000` (v0.1) to **`0.669`** mean score.
  - `ensemble` spans continuous correlations (including **all-positive FWL** pairs where orthogonal beats collinear), explicit `blend_weight` (`0.30/0.40/0.50`), expensive-winner pairs, noisy-hedge traps, and fee-gated abstention (**`20.0%`** optimal abstain rate; all 4 fee ranks win).
  - `discovery` is **fully stochastic** under `--private` with exact `Decimal` Bonferroni boundary checks, negative-gain traps, and a coherent $H_0 / H_1$ future model.
- **Two evaluation tracks** — `explicit` (exact quantitative specification) and `diagnostic` (realistic research-memo framing without naming the method).
- **Fixed placeholder-copy prompt bug** — replaced the literal `{"action":"ID"}` example with descriptive JSON instructions across Harbor and direct-chat prompts.
- **Separated error taxonomy & multi-repeat scoring** — `grade.py` and `report.py` report `valid_format`, `literal_placeholder`, `feasible`, `infeasible_reason` (`invalid_format`, `literal_placeholder`, `abstention_forbidden`, `bonferroni_ineligible`, `unknown_action`), cluster-bootstrapped 95% CIs, and multi-repeat `pass@k` / `flip_rate`.
- **Network-isolated Harbor 1.4 & Kaggle Benchmarks SDK adapter** — `task.toml` enforces `network_mode = "no-network"` in both `[verifier]` and `[environment]` alongside `environment/docker-compose.yaml`; [`alphaselect/kaggle_bench.py`](alphaselect/kaggle_bench.py) registers `@kbench.task` callables with zero mandatory dependencies.

## Task Families (v0.2)

Each family has 15 matched pairs (30 tasks). The model sees one prompt at a time with no memory between tasks.

| Family | Decision | Key Anti-Shortcut Mechanism |
|---|---|---|
| [Cohorts](examples/cohort.md) | Maximize expected accuracy under `target_weights` across 3 strata. | Lighter-strata overturn pairs + Simpson count shifts (`100%` naive flip rate across pairs). |
| [Scaling](examples/scaling.md) | Select highest within-cohort z-score `z = (score - mean) / std`. | Heteroskedastic double reversal breaks both raw `score` and `score - cohort_mean` (plus control pairs). |
| [Ensembles](examples/ensemble.md) | Blend one candidate at `blend_weight` with incumbent, or `abstain`. | All-positive FWL pairs, noisy-hedge traps, expensive orthogonal winners, and fee-gated abstention. |
| [Discovery](examples/discovery.md) | Choose highest positive gain passing `Decimal` Bonferroni at 5%, or `abstain`. | Stochastic `p`/`trials`, exact boundary pass/fail pairs, and negative-gain traps. |

See also the unprompted [diagnostic-track scaling example](examples/diagnostic_scaling.md).

## Reproduce Locally

Use Python 3.11 or newer. Core generation, controls, auditing, grading, and HTTP evaluation use only the standard library.

```sh
make test              # unit, isolation, Decimal boundary, Kaggle mock & audit tests
make lint              # ruff check .
make baselines         # deterministic + adversarial shortcut controls on public seed
make audit             # 200-seed (24,000-task) anti-shortcut and balance audit
make pilot             # build 120 explicit-track Harbor tasks in runs/public
make pilot-diagnostic  # build 120 diagnostic-track Harbor tasks in runs/public-diagnostic
# Optional Docker verification with uv and Harbor 0.28.0
make oracle
```

Verified Harbor 0.28.0 Docker oracle parity on the public v0.2 set: `120 / 120` completed, `0` errors, mean reward **`0.954702`** vs. local `policy` **`0.954702`** (diff `2.07e-7`).

### Blind Private Evaluation & Multi-Repeat Grading

```sh
python3 -m alphaselect build runs/round-01 --private --track explicit
# Give only runs/round-01/prompts/ to the model. Save each reply as answers/<id>.json.
python3 -m alphaselect grade runs/round-01 rep1/answers rep2/answers rep3/answers
```

Keep `records.json`, `manifest.json`, `tasks/`, and seeds outside the model's accessible filesystem.

### Direct Model Evaluation Harness (Stdlib HTTP)

```sh
# Keys are read strictly from OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY.
python3 -m alphaselect eval runs/public --provider openai --model gpt-6.2-sol \
  --track explicit --repeats 3 --temperature 0.0 --out runs/eval-openai
```

### Kaggle Benchmarks SDK

Use [`examples/kaggle_benchmark.py`](examples/kaggle_benchmark.py) directly inside a Kaggle Benchmarks notebook, or call `register_kaggle_tasks(kbench, seed="public", track="explicit" | "diagnostic")` from [`alphaselect/kaggle_bench.py`](alphaselect/kaggle_bench.py).

## Reference & Adversarial Shortcut Controls

### Public Set (120 tasks, 60 pairs — [`examples/controls.json`](examples/controls.json))

| Control | Score | Rule Acc. | Pairs Solved | 95% CI | Cohort | Scaling | Ensemble | Discovery |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `policy` (reference rule) | **0.9547** | 100.0% | **60 / 60** | `[0.936, 0.973]` | 0.9948 | 1.0000 | 0.9456 | 0.8784 |
| `combined_shortcut` | 0.5967 | 58.3% | 26 / 60 | `[0.499, 0.690]` | 0.6615 | 0.6095 | 0.5040 | 0.6118 |
| `high_trials_abstain` | 0.5440 | 53.3% | 16 / 60 | `[0.473, 0.615]` | 0.5360 | 0.5000 | 0.5283 | 0.6118 |
| `heavier_stratum` | 0.5171 | 51.7% | 20 / 60 | `[0.429, 0.605]` | 0.6615 | 0.5000 | 0.5283 | 0.3784 |
| `mean_centered` | 0.5131 | 47.5% | 10 / 60 | `[0.454, 0.573]` | 0.5360 | 0.6095 | 0.5283 | 0.3784 |
| `naive` (standalone) | 0.4857 | 47.5% | 10 / 60 | `[0.420, 0.551]` | 0.5360 | 0.5000 | 0.5283 | 0.3784 |
| `sign_flip` | 0.4796 | 48.3% | 10 / 60 | `[0.407, 0.552]` | 0.5360 | 0.5000 | 0.5040 | 0.3784 |
| `abstain` | 0.1518 | 12.5% | 2 / 60 | `[0.096, 0.211]` | 0.0000 | 0.0000 | 0.2582 | 0.3489 |

### 200-Seed Private Audit (24,000 tasks — [`examples/audit.json`](examples/audit.json))

All **10 / 10** structural audit checks pass (`"passed": true`):

- `policy`: mean score **`0.9569`**, paired accuracy **`100.0%`** (`12,000 / 12,000` pairs)
- `combined_shortcut`: mean score **`0.6383`** (max seed `0.6720` — **>31 pp** below `policy`)
- `naive`: mean score **`0.4642`**
- `cohort_naive_flip_rate`: **`100.0%`** | `scaling_mean_centered_reversal_rate`: **`50.0%`**
- `ensemble_abstain_rate`: **`20.0%`** | `discovery_abstain_rate`: **`30.0%`** | all 4 ensemble fee ranks win (`{0: 1278, 1: 2713, 2: 336, 3: 473}`)
- Minimum development margins across all 24,000 tasks: `cohort 0.030`, `scaling 0.547`, `ensemble 0.025`, `discovery 0.251`

## Scoring

For feasible actions, the reward is half exact agreement with the stated development rule and half normalized future utility: accuracy on 600 new trials (`cohort`), mean held-out latent skill (`scaling`), negative blended MSE net of fee on 60 later dates (`ensemble`), or mean gain on 60 held-out observations (`discovery`). With feasible utilities from `L` to `H`, regret is `(H - U) / (H - L)` (or `0` in a tie), and `score = (correct + 1 - regret) / 2`. Invalid or infeasible actions earn `0` with unit regret. Harbor writes both `/logs/verifier/reward.txt` and `/logs/verifier/details.json`.

## Response format check

The frozen v0.1 `SmolLM2-360M-Instruct` (MLX 6-bit) format-sensitivity receipt ([`examples/format-check.json`](examples/format-check.json)) remains reproducible via `alphaselect/v01.py` (v0.2 replaced the literal `{"action":"ID"}` placeholder with descriptive JSON instructions based on this finding):

| Wording (v0.1 frozen) | Attempts | Invalid format | Literal `ID` | Feasible | Correct | Score |
|---|---:|---:|---:|---:|---:|---:|
| JSON example (`{"action":"ID"}`) | 90 | 1 | 84 | 5 | 3 | 0.0365 |
| Written description | 90 | 26 | 0 | 57 | 19 | 0.2444 |

Rescore offline with `python3 -m alphaselect.format_check`.

## License

MIT License — see [`LICENSE`](LICENSE).
