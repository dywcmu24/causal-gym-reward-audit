"""Side-by-side report for hosted training runs: fixed-eval points + training samples by outcome."""
import json, glob, collections, statistics as st, sys

BASE = "outputs/hosted/"
RUNS = collections.OrderedDict([
    ("R0", "r0-s1-b32_lzn609kzna2oowta126fhgwb"), ("R0s", "r0ns-s1-b32_xitdks7gpolf0cvsi4rco21w"),
    ("R1s", "r1s-s1-b32_q6ezadai1dllm4x7z6n7vp81"), ("R2s", "r2s-s1-b32_k5ce14xdbxu3igfh8p92afek"),
])
J = lambda x: json.loads(x) if isinstance(x, str) else x
E = "eval/causal-gym-arms-eval-v1/all/"

print("=== fixed eval (same 18 tasks x 2, upstream R0 scoring, judge off) : reward / submit / covered / turns")
for name, d in RUNS.items():
    M = {m["step"]: m for m in json.load(open(BASE + d + "/metrics.json"))["metrics"]}
    pts = [(s, m) for s, m in sorted(M.items()) if m.get(E + "rewards/causal_reward/mean") is not None]
    print(f"  {name:<4}", "   ".join(f"[{s:>2}] {m[E+'rewards/causal_reward/mean']:.3f} / {m[E+'metrics/submit_calls/mean']:.2f} / {m[E+'metrics/ci_covered/mean']:.2f} / {m[E+'num_turns/mean']:.1f}" for s, m in pts))

def cat(m):
    r0 = m["reward_r0"]
    if m["submit_calls"] > 0:
        return "floor" if r0 <= -0.999 else ("good" if r0 >= 0.3 else "weak")
    return "nosub_cap" if m["turns_used"] >= 20 else "nosub_early"

ph = lambda s: "1-4" if s <= 4 else ("5-10" if s <= 10 else ("11-15" if s <= 15 else "16-20"))
print("\n=== training samples by phase (raw reward_r0 clipped at -1, silence = 0, so all arms share one scale)")
print(f"{'arm':<5}{'phase':<7}{'n':>4}{'submit':>8}{'good':>7}{'floor':>7}{'cap':>6}{'early':>7}{'sub_mean':>10}{'all_mean':>10}{'wr_med':>8}{'wr_p25':>8}{'covered':>9}{'turns':>7}{'judge':>7}")
for name, d in RUNS.items():
    A = []
    for s in range(1, 21):
        for x in json.load(open(BASE + d + f"/samples/step{s}.json"))["samples"]:
            m = J(x["metrics"]); A.append((s, m, cat(m)))
    for P in ["1-4", "5-10", "11-15", "16-20"]:
        X = [a for a in A if ph(a[0]) == P]; N = len(X); c = collections.Counter(a[2] for a in X)
        sub = [a[1] for a in X if a[1]["submit_calls"] > 0]
        clip = lambda m: max(-1.0, m["reward_r0"])
        wr = sorted(m["width_ratio"] for m in sub if isinstance(m.get("width_ratio"), (int, float)) and m["width_ratio"] == m["width_ratio"])
        jd = [m["judge_score"] for m in sub if m.get("judge_scored") == 1.0]
        print(f"{name:<5}{P:<7}{N:>4}{len(sub)/N:>8.2f}{c['good']/N:>7.2f}{c['floor']/N:>7.2f}{c['nosub_cap']/N:>6.2f}{c['nosub_early']/N:>7.2f}{st.mean(clip(m) for m in sub):>10.3f}{st.mean(clip(a[1]) for a in X):>10.3f}{st.median(wr):>8.2f}{wr[len(wr)//4]:>8.2f}{st.mean(m['ci_covered'] for m in sub):>9.2f}{st.mean(a[1]['turns_used'] for a in X):>7.1f}{(st.mean(jd) if jd else float('nan')):>7.2f}")
    print()
