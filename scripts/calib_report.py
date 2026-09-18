"""Calibration report for a causal_gym_arms eval run.

Usage:
    uv run python scripts/calib_report.py outputs/<run>/traces.jsonl [--pass 0.7]

Prints, per family x difficulty: n, submit rate, mean reward_r0, pass rate (reward >= threshold),
coverage, mean width_ratio, mean turns, error rate. Then the overall row and the GRPO-relevant
verdict: which cells sit in the 20-60% pass band (mixed groups -> gradient).
"""

import argparse
import json
import statistics as st
from collections import defaultdict


def load(path):
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--pass", dest="thr", type=float, default=0.7, help="reward threshold counted as pass")
    a = ap.parse_args()

    cells = defaultdict(list)
    for ep in load(a.traces):
        t = ep["traces"][0]
        d = t["task"]["data"]
        m = t.get("metrics") or {}
        r = (t.get("rewards") or {}).get("causal_reward")
        reward = r["score"] if r else None
        cells[(d["family"], d["difficulty"])].append(
            {
                "ok": bool(t.get("ok")),
                "reward": m.get("reward_r0", reward),
                "submitted": (m.get("submit_calls") or 0) > 0,
                "covered": m.get("ci_covered"),
                "width_ratio": m.get("width_ratio"),
                "turns": m.get("turns_used"),
            }
        )

    def mean(xs):
        xs = [x for x in xs if isinstance(x, (int, float)) and x == x]
        return st.mean(xs) if xs else float("nan")

    order = {"easy": 0, "medium": 1, "hard": 2}
    rows = []
    print(f"{'family':<12} {'diff':<7} {'n':>3} {'err':>5} {'submit':>7} {'mean_r':>7} {'pass':>6} {'cover':>6} {'wratio':>7} {'turns':>6}")
    for (fam, diff), xs in sorted(cells.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], 9))):
        ok = [x for x in xs if x["ok"]]
        err = 1 - len(ok) / len(xs)
        sub = mean([x["submitted"] for x in ok])
        mr = mean([x["reward"] for x in ok])
        ps = mean([(x["reward"] or 0) >= a.thr for x in ok])
        cov = mean([x["covered"] for x in ok])
        wr = mean([x["width_ratio"] for x in ok if x["submitted"]])
        tu = mean([x["turns"] for x in ok])
        rows.append((fam, diff, len(xs), ps))
        print(f"{fam:<12} {diff:<7} {len(xs):>3} {err:>5.0%} {sub:>7.0%} {mr:>7.3f} {ps:>6.0%} {cov:>6.0%} {wr:>7.2f} {tu:>6.1f}")

    allx = [x for xs in cells.values() for x in xs if x["ok"]]
    n_all = sum(len(xs) for xs in cells.values())
    print(f"\nALL n={n_all} err={1-len(allx)/n_all:.0%} submit={mean([x['submitted'] for x in allx]):.0%} "
          f"mean_r={mean([x['reward'] for x in allx]):.3f} pass={mean([(x['reward'] or 0)>=a.thr for x in allx]):.0%}")
    band = [f"{f}/{d}" for f, d, n, p in rows if 0.2 <= p <= 0.6]
    low = [f"{f}/{d}" for f, d, n, p in rows if p < 0.2]
    high = [f"{f}/{d}" for f, d, n, p in rows if p > 0.6]
    print(f"\nGRPO band (20-60% pass): {band or '-'}\ntoo hard (<20%): {low or '-'}\ntoo easy (>60%): {high or '-'}")


if __name__ == "__main__":
    main()
