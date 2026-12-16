"""Paired offline comparison of two local eval runs on the same tasks.

Usage: python scripts/paired_ci.py BASE_TRACES.jsonl TRAINED_TRACES.jsonl [--csv OUT.csv]

Each task is run twice per model. Rollouts that errored are dropped, the remaining
scores are averaged per task, and the per-task differences are bootstrapped
(20,000 resamples, percentile interval, fixed seed).
"""
import csv
import json
import random
import statistics as st
import sys


def per_task(path):
    scores = {}
    for line in open(path):
        if not line.strip():
            continue
        trace = json.loads(line)["traces"][0]
        reward = (trace.get("rewards") or {}).get("causal_reward")
        if trace.get("ok") and reward is not None:
            scores.setdefault(trace["task"]["data"]["task_id"], []).append(reward["score"])
    return {task: st.mean(values) for task, values in scores.items()}


def main(argv):
    base, trained = per_task(argv[1]), per_task(argv[2])
    tasks = sorted(set(base) & set(trained))
    diffs = [trained[t] - base[t] for t in tasks]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(20000))
    up = sum(d > 0 for d in diffs)
    down = sum(d < 0 for d in diffs)
    print(f"tasks: {len(tasks)}  up/down/tied: {up}/{down}/{len(tasks) - up - down}")
    print(f"mean paired difference: {st.mean(diffs):+.3f}")
    print(f"95% bootstrap interval: {boots[499]:+.3f} to {boots[19499]:+.3f}")
    if "--csv" in argv:
        with open(argv[argv.index("--csv") + 1], "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["task_id", "base", "trained", "difference"])
            for t in tasks:
                writer.writerow([t, f"{base[t]:.4f}", f"{trained[t]:.4f}", f"{trained[t] - base[t]:+.4f}"])


if __name__ == "__main__":
    main(sys.argv)
