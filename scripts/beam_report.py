"""Summarise a local 'beam' eval run (eval-v1 subset) so runs can be compared side by side."""
import json, sys, collections, statistics as st

def load(path):
    out = []
    for line in open(path):
        if not line.strip():
            continue
        t = json.loads(line)["traces"][0]
        m = t.get("metrics") or {}; d = t["task"]["data"]
        err = (t.get("errors") or [{}])[0].get("type") if not t.get("ok") else None
        r = (t.get("rewards") or {}).get("causal_reward")
        nodes = t.get("nodes") or []
        out.append(dict(task=d["task_id"], fam=d["family"], diff=d["difficulty"], err=err,
                        sub=int(m.get("submit_calls") or 0) > 0, reward=None if r is None else r["score"],
                        r0=m.get("reward_r0"), cov=m.get("ci_covered"), wr=m.get("width_ratio"), turns=m.get("turns_used"),
                        finish=(t.get("calls") or [{}])[-1].get("finish_reason"),
                        think=sum(len(str((n.get("message") or {}).get("reasoning_content") or "")) for n in nodes),
                        model=(t.get("calls") or [{}])[0].get("model")))
    return out

def summarise(name, R):
    ok = [r for r in R if not r["err"]]; sub = [r for r in ok if r["sub"]]
    mean = lambda xs: st.mean(xs) if xs else float("nan")
    wr = [r["wr"] for r in sub if isinstance(r["wr"], (int, float)) and r["wr"] == r["wr"]]
    print(f"\n### {name}: n={len(R)} ok={len(ok)} errors={dict(collections.Counter(r['err'] for r in R if r['err']))} model={R[0]['model']}")
    print(f"mean reward (floored, silence=0) = {mean([r['reward'] for r in ok]):.3f} | submit = {len(sub)/len(ok):.2f} | covered = {mean([r['cov'] or 0 for r in ok]):.2f} | turns = {mean([r['turns'] for r in ok]):.1f}")
    print(f"submitters: mean reward = {mean([r['reward'] for r in sub]):.3f} | confident-wrong (<=-1) = {sum(r['reward']<=-0.999 for r in sub)}/{len(sub)} | median width_ratio = {st.median(wr) if wr else float('nan'):.2f}")
    non = [r for r in ok if not r["sub"]]
    print(f"non-submitters: {len(non)}  at cap(20)={sum((r['turns'] or 0)>=20 for r in non)}  finish=length: {sum(r['finish']=='length' for r in non)} | thinking chars total = {sum(r['think'] for r in R)}")
    print("by difficulty (submit / mean reward):", {d: (round(sum(r['sub'] for r in ok if r['diff']==d)/max(1,sum(1 for r in ok if r['diff']==d)),2), round(mean([r['reward'] for r in ok if r['diff']==d]),2)) for d in ['easy','medium','hard']})
    print("by family     (submit / mean reward):", {f: (round(sum(r['sub'] for r in ok if r['fam']==f)/max(1,sum(1 for r in ok if r['fam']==f)),2), round(mean([r['reward'] for r in ok if r['fam']==f]),2)) for f in ['ate','adjustment','null_detect']})

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        summarise(name, load(path))
