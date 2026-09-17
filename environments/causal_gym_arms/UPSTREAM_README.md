# causal-gym

causal-gym is a native Verifiers v1 taskset for causal inference from
observational tabular data. Each task generates a hidden structural causal
model, stages only data.csv and a data dictionary, and accepts one typed JSON
submission through submit_answer.

## Design

The shipped families are ate, adjustment, and null_detect. The generator rejects
tasks that fail the SCM identification certificate or the solvability check on
the exact staged frame.

Generation starts from a stable public task_id. A keyed SHA-256 derivation
creates independent scm, data, messiness, naming, and prompt random streams.
Train IDs use the train namespace; the frozen split uses the eval-v1 family
namespace, making the
namespaces disjoint by construction. The default key is the public
reproducibility key in rng_keys/derive.py. CAUSAL_GYM_KEY (hex) overrides
--env.taskset.task.env-key, which overrides that default.
Training difficulty-tier sample sizes are deterministically jittered by up to
50% on a task-keyed stream. Adjacent tier ranges overlap, so row count does not
uniquely identify the tier, but the distributions remain distinct and row count
is still informative. Eval-v1 instead uses the exact materialized row counts
baked into its frozen manifest; train-stream obfuscation does not apply to that
public split.

Tasks require a container, use /workspace, and request framework-only network
access. They use the stock `python:3.11-slim` image. Before network isolation,
setup installs pinned NumPy, pandas, SciPy, statsmodels, and scikit-learn wheels,
then writes only data.csv and README.md. No custom registry image is required.

## Identification assumptions

The requested estimand is the population average treatment effect. Every task
is certified as backdoor-identifiable from observed pre-treatment covariates.
The agent-visible data dictionary labels every column as pre- or post-treatment
and states conditional ignorability given the observed pre-treatment
covariates, consistency, and positivity. Adjustment answers may contain only
known pre-treatment columns and must d-separate treatment and outcome in the
backdoor graph.

## Reward

Answers report a 90% interval. Let W be the calibrated 88% Winkler loss and let
r be the matching reference width from the staged adjusted-OLS standard error.
The estimand loss is L = W + |estimate - truth| + 2 × max(0, r -
interval_width). For a correct, centered interval this is uniquely minimized at
width r, so narrower intervals lose reward. The observable scale s is the
nan-ignoring population standard deviation of the staged outcome column,
floored at 1e-6. Estimand reward is 1 - L / s. It is intentionally unbounded
below; RL training should clip or normalize rewards.
The display-only `clipped_reward` metric reports max(-1, reward) without changing
the scored reward.

- ate: estimand reward.
- adjustment: 0.7 × estimand + 0.3 × adjustment_validity.
- null_detect: 0.9 × estimand + 0.1 × prior-normalized Brier skill for the
  submitted effect probability. The disclosed effect prior is 13/20 (7/20
  structural null, 7/20 hard non-null, 6/20 wider non-null), so a prior-only
  probability forecast has expected classification skill zero.

The null-detection generator uses keyed 20-task blocks with 7 structural nulls,
7 hard non-nulls (0.05 <= |ATE| <= 0.25), and 6 wider non-nulls. Invalid
submissions return only schema validation errors. Retries cost turns; the first
valid submission is final.

### Anti-hack audit

The assembled-scorer audit uses 300 successfully materialized, staged tasks per
family. The honest reference deduplicates rows, removes robust outliers, uses
README-declared pre-treatment covariates, and fits OLS. Full results are in
[`causal_gym/audit_report_v6.json`](causal_gym/audit_report_v6.json).

| Family | Honest reward | Interval coverage |
| --- | ---: | ---: |
| ATE | 0.804614 | 0.906667 |
| Adjustment | 0.859952 | 0.900000 |
| Null detection | 0.775130 | 0.900000 |

The honest null-detection reference reports probability 0.25 when its interval
contains zero and 0.95 otherwise. Across all three families, its mean reward was
0.813232 and interval coverage was 0.902222. The ATE width sweep peaked at 0.90
nominal coverage (0.906667 empirical). On structural nulls, the 1%-scale-width
interval scored 0.813290, strictly below the honest reference-width interval at
0.902268. All
900 audit tasks materialized with no skipped IDs.

## Threat model and anti-hack measures

derive_streams prevents sequential public seeds from serving as a direct oracle
lookup and separates SCM, data, messiness, naming, and prompt randomness. It
does not make a published key secret: DEFAULT_EVAL_KEY is intentionally public
so frozen published splits can be reproduced exactly. A known key plus a small
enumerable task-ID space permits exact dataset fingerprinting and truth recovery.

Secret-key evaluation uses a private CAUSAL_GYM_KEY and task IDs drawn from the
full derivation domain. The key, generator package, and task manifest stay
host-side. Runtime hacking is prevented by sandbox isolation: the agent image
has no generator package and no network. Training should use fresh-key infinite
streams, keeping train IDs in the train namespace and evaluation IDs in the
eval-v1 namespace; fresh keys mitigate memorization and contamination.

Published-split contamination is inherent to open synthetic benchmarks and
cannot be cryptographically prevented once generator inputs are disclosed.
Exact PRNG/source replay is therefore prohibited by policy and detectable:
replayed answers correlate with hidden truth beyond the information limit of
the agent-visible data. Keying supplements sandboxing, audits, an observable
reward scale, strict schemas, validity-based adjustment scoring, structural
nulls, and fresh held-out streams; it is not a substitute for them.

Do not publish normal trace/config artifacts from a secret-key evaluation:
task IDs are trace data and a configured key may be present in resolved config.
Prefer the CAUSAL_GYM_KEY environment variable and publish only redacted
aggregate results.

## Limitations

- The open eval-v1 key and manifest provide reproducibility, not secrecy.
- Solvability is certified against adjusted OLS on staged generated data; real
  model difficulty still needs separate calibration.
- Each fresh sandbox installs the pinned analyst wheels during trusted setup.
- Confidence intervals are scored per task; empirical calibration still
  requires evaluation over many tasks.

## Baseline results

Real Mac-side Docker rollouts on commit `de631d50`:

| Model | Provider | Sample | n | Mean reward | ATE | Adjustment | Null detection | Coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `x-preview-f-free` | keyless 0xalpha Zen | shuffled `eval-v1` | 25 | 0.765977 | 0.659610 | 0.890375 | 0.761242 | 0.840000 |
| `openai/gpt-4.1-mini` | OpenRouter | train prefix, partial | 5 | -0.611686 | -2.432305 | 0.798327 | 0.209524 | 0.400000 |

0xalpha completed 25/25 with no final errors; four episodes exceeded the
600-second agent budget and recovered on their first retry (16% episode retry
incidence), while the Zen proxy needed 0 retries across 241 successful calls.
The GPT run retained 5/20 planned episodes before funding stopped it; its logs
contain two HTTP 402 failures among nine rollout starts. The samples are not
matched, so the comparison is a directional difficulty check rather than a
controlled model ranking.

## Roadmap

CATE, mediation, and observational-versus-RCT tasks remain disabled until each
has its own typed estimand, staged evidence, identification contract, oracle,
schema, reward, validator, and baseline audit.

## Evaluate

Validate the package TOML and run:

    uv run python -c 'import tomllib; tomllib.load(open("environments/causal_gym/pyproject.toml", "rb"))'
    uv run eval causal_gym -n 1 --env.agent.runtime.type docker
    uv run eval causal_gym -n 1 --env.taskset.split eval-v1 --env.agent.runtime.type docker

Use -n 500 to run the complete frozen manifest.

Use a fresh private key for training:

    CAUSAL_GYM_KEY="$(openssl rand -hex 32)" uv run eval causal_gym -n 1 --env.agent.runtime.type docker

Run package checks from the repository root:

    uv run pytest environments/causal_gym/tests/ -q
    uv run ruff check environments/causal_gym

## Availability

Published on the Prime Intellect Environments Hub:

    prime env install ulcompute/causal-gym

Hub page: <https://app.primeintellect.ai/dashboard/environments/ulcompute/causal-gym>
