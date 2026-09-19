"""Per-rollout table for a turn-cap comparison run: when (if) it submitted, why it ended, thinking on/off."""
import json, sys

def rows(path):
    for line in open(path):
        if not line.strip():
            continue
        t = json.loads(line)["traces"][0]
        m = t.get("metrics") or {}
        err = (t.get("errors") or [{}])[0].get("type") if not t.get("ok") else None
        nodes = t.get("nodes") or []
        think = sum(len(str((n.get("message") or {}).get("reasoning_content") or "")) for n in nodes)
        call = (t.get("calls") or [{}])[-1]
        r = (t.get("rewards") or {}).get("causal_reward")
        yield {
            "task": t["task"]["data"]["task_id"], "err": err, "turns": m.get("turns_used"),
            "sub": int(m.get("submit_calls") or 0), "reward": None if r is None else r["score"],
            "r0": m.get("reward_r0"), "wr": m.get("width_ratio"), "finish": call.get("finish_reason"),
            "stop": t.get("stop_condition") or t.get("stop_reason"), "think_chars": think,
            "big_out": max((len(str((n.get("message") or {}).get("content") or "")) for n in nodes
                            if (n.get("message") or {}).get("role") == "tool"), default=0),
        }

def main(path, cap):
    R = list(rows(path)); ok = [r for r in R if not r["err"]]
    print(f"{'task':<22}{'turns':>6}{'sub':>4}{'reward':>8}{'wratio':>7}  {'finish':<11}{'max_tool_out':>13}{'think':>7}  err")
    for r in R:
        wr = "" if r["wr"] is None or r["wr"] != r["wr"] else f"{r['wr']:.2f}"
        rew = "" if r["reward"] is None else f"{r['reward']:.2f}"
        print(f"{r['task']:<22}{str(r['turns'] or ''):>6}{r['sub']:>4}{rew:>8}{wr:>7}  {str(r['finish']):<11}{r['big_out']:>13}{r['think_chars']:>7}  {r['err'] or ''}")
    sub = [r for r in ok if r["sub"] > 0]; non = [r for r in ok if r["sub"] == 0]
    at_cap = [r for r in non if (r["turns"] or 0) >= cap]
    print(f"\ncap={cap}  ok={len(ok)}/{len(R)}  submitted={len(sub)}/{len(ok)}  hit cap without submitting={len(at_cap)}  ended early without submitting={len(non)-len(at_cap)}")
    print(f"submit turns: {sorted(int(r['turns']) for r in sub)}   mean reward (all ok)={sum((r['reward'] or 0) for r in ok)/max(1,len(ok)):.3f}   mean reward (submitters)={sum(r['reward'] for r in sub)/max(1,len(sub)):.3f}")
    print(f"thinking chars total={sum(r['think_chars'] for r in R)} (0 means thinking really was off)")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
