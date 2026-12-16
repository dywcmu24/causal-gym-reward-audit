# Reward audit on causal-gym

A small, controlled study of how one reward default changes what an RL fine-tune learns.

I took a third-party RL environment ([causal-gym](environments/causal_gym_arms/UPSTREAM_README.md): causal inference on tabular data, scored against a hidden true effect), left its task generator and grader untouched, and ran four short GRPO + LoRA fine-tunes of Qwen3.5-4B that differ in the training reward only. Every run was scored on the same 18 held-out tasks with the unchanged upstream grader.

## Result

The upstream reward scores a rollout that never submits an answer as 0. A wrong answer can score as low as -1, so staying silent is the safer move.

Fixed eval, same 18 tasks x 2 rollouts, upstream scoring ([results/fixed_eval.csv](results/fixed_eval.csv)):

| Run | Training reward | Step 1 | Step 10 | Step 20 |
|---|---|---|---|---|
| R0 | upstream: no submission = 0 | 0.52 | 0.25 | 0.33 |
| R0s | no submission = -0.5 | 0.58 | 0.60 | 0.82 |
| R1s | R0s without the interval-width penalty | 0.49 | 0.67 | 0.61 |
| R2s | R0s plus 0.3 x a rubric judge's score | 0.57 | 0.67 | 0.68 |

- With the upstream default, the eval reward fell from 0.52 to 0.33 and the share of rollouts that submitted fell from 0.64 to 0.39.
- With non-submissions scored -0.5, the eval reward rose in all three runs.
- Offline check: the R0s adapter and the base model were run locally, network cut, on the same 18 tasks. Mean reward was 0.71 against 0.41. Paired by task, the difference is +0.31 (95% bootstrap interval +0.07 to +0.57, n = 18). See [results/offline_paired.csv](results/offline_paired.csv) and `scripts/paired_ci.py`.

Two more things the runs showed:

- Reading only the mean score of rollouts that submitted gives the opposite conclusion for R0. That mean rose from 0.57 to 0.89 while the number of submitters halved.
- The 9B rubric judge used in R2s could not tell good analyses from wrong ones. Over 525 scored trajectories it gave 0.74 on average to answers the grader scored well (n = 482) and 0.77 to answers it scored as wrong (n = 40).

## Limits

- R0 is a single run. Why it declined is not established. My first explanation (the model rationally avoids answering) did not survive the data: not submitting had a negative advantage in 80 of 81 training groups.
- R1s and R2s each change one more term than R0s, but those terms barely moved the training signal, so the three -0.5 runs are closer to three repeats than to three separate experiments.
- Hosted training sandboxes had network access and no per-episode time budget, which differs from the upstream design. The offline comparison above is the reading I rely on.
- 18 eval tasks, 20 training steps, one base model.

## What is in this repo

| Path | Contents |
|---|---|
| `environments/causal_gym_arms/causal_gym_arms/` | My reward variants, logging-only probes, and request interceptors |
| `environments/causal_gym_arms/causal_gym/` | Vendored upstream causal-gym v0.1.2 (MIT), unmodified apart from one compatibility shim. See `NOTICE.md` |
| `train/` | Hosted training configs for the four runs |
| `configs/beam/` | Local offline eval configs |
| `scripts/` | Report scripts for runs and traces |
| `results/` | The two tables behind the numbers above |
| `SPEC.md` | The pre-registered plan and its revisions (in Chinese) |

Raw rollout traces are not included.

## Reproduce the offline interval

```
python scripts/paired_ci.py BASE_TRACES.jsonl TRAINED_TRACES.jsonl
```

Traces come from `uv run eval @ configs/beam/base.json` and `configs/beam/r0s_step20.json`. The second needs a deployed adapter.

## Credits

causal-gym is by ulcompute, published on the Prime Intellect Environments Hub under MIT. Training ran on Prime Intellect hosted training with the `verifiers` library.
