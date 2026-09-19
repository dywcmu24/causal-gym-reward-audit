"""What does an uninformed-but-submitting analyst earn under the upstream (R0) scorer?

Anchors for choosing the score of a non-submission: if "submit something lazy" beats "submit nothing",
abstaining is never the rational move. Uses the private-key train stream, easy+medium, first N tasks.
"""
import statistics as st, sys
import numpy as np
import causal_gym_arms.taskset as mod
from causal_gym.taskset import _pipeline

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150

class _S:  # minimal stand-in for trace.state
    def __init__(self, a): self.answer = a
class _T:
    def __init__(self, a): self.state = _S(a)

ts = mod.CausalGymArmsTaskset(mod.ArmsConfig(split="train", max_tasks=N, task=mod.ArmsTaskConfig(arm="r0", reward_floor=None)))
rows = {k: {"ate": [], "adjustment": [], "null_detect": []} for k in ("naive_diff", "zero_ref", "zero_wide", "naive_wide")}
for task in ts.load():
    d = task.data
    spec, frame, _, rename = _pipeline(task._env_key, d.task_id, d.family, d.n_rows, d.difficulty)
    t, y = rename[spec.treatment], rename[spec.outcome]
    df = frame[[t, y]].dropna()
    tv, yv = df[t].to_numpy(float), df[y].to_numpy(float)
    # unadjusted slope of outcome on treatment (difference in means when treatment is binary) + its SE
    tc = tv - tv.mean(); beta = float((tc * (yv - yv.mean())).sum() / (tc ** 2).sum())
    resid = yv - yv.mean() - beta * tc
    se = float(np.sqrt((resid ** 2).sum() / (len(yv) - 2) / (tc ** 2).sum()))
    ref = mod._reference_width(task._env_key, d.task_id, d.family, d.n_rows, d.difficulty)
    sd = float(np.nanstd(yv))
    def ans(est, half):
        a = {"estimate": est, "ci_low": est - half, "ci_high": est + half}
        if d.family == "adjustment": a["adjustment_set"] = []
        if d.family == "null_detect": a["effect_probability"] = 13 / 20  # the disclosed prior
        return a
    cands = {"naive_diff": ans(beta, 1.645 * se), "zero_ref": ans(0.0, ref / 2), "zero_wide": ans(0.0, sd), "naive_wide": ans(beta, sd)}
    for k, a in cands.items():
        rows[k][d.family].append(task._scored(_T(a), "r0"))

print(f"n tasks = {N}; rewards are RAW upstream R0 (no floor); 'floored' applies max(-1, r)")
print(f"{'strategy':<12}{'family':<13}{'mean_raw':>9}{'median':>8}{'mean_floored':>13}{'share<0':>8}{'share<=-1':>10}")
for k, fam in rows.items():
    allv = []
    for f, v in fam.items():
        allv += v
        print(f"{k:<12}{f:<13}{st.mean(v):>9.2f}{st.median(v):>8.2f}{st.mean(max(-1, x) for x in v):>13.2f}{sum(x < 0 for x in v)/len(v):>8.2f}{sum(x <= -1 for x in v)/len(v):>10.2f}")
    print(f"{k:<12}{'ALL':<13}{st.mean(allv):>9.2f}{st.median(allv):>8.2f}{st.mean(max(-1, x) for x in allv):>13.2f}{sum(x < 0 for x in allv)/len(allv):>8.2f}{sum(x <= -1 for x in allv)/len(allv):>10.2f}\n")
