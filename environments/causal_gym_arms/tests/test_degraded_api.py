"""The hosted image ships an older verifiers build without the interceptor API.

0.1.17 put `_scored` inside the `if _HAS_INTERCEPT:` block by accident: everything passed
locally (API present) and every rollout failed at scoring on the hosted run (API absent).
These tests exercise the *whole* hook surface (stop, rewards, metrics) in both modes, so a
degraded build can never again lose a method silently.
"""

import asyncio
import importlib

import pytest

import verifiers.v1 as vf


class _State:
    family = "ate"
    answer = None


class _Node:
    def __init__(self, role, content="", tool_calls=None, sampled=False):
        self.message = type("M", (), {"role": role, "content": content, "tool_calls": tool_calls})()
        self.sampled = sampled


class _Trace:
    def __init__(self, answer):
        self.state = _State()
        self.state.answer = answer
        self.nodes = [
            _Node("user", "prompt"),
            _Node("assistant", "", [type("C", (), {"name": "submit_answer"})()], sampled=True),
        ]

    @property
    def num_turns(self):
        return sum(1 for n in self.nodes if n.sampled)


def _load(without_intercept: bool):
    saved = getattr(vf, "intercept", None)
    if without_intercept and saved is not None:
        del vf.intercept
    try:
        import causal_gym_arms.taskset as mod

        mod = importlib.reload(mod)
        ts = mod.CausalGymArmsTaskset(
            mod.ArmsConfig(split="eval-v1", max_tasks=1, task=mod.ArmsTaskConfig(arm="r0"))
        )
        return mod, next(iter(ts.load()))  # load() exists on every verifiers build we target
    finally:
        if without_intercept and saved is not None:
            vf.intercept = saved


@pytest.mark.parametrize("without_intercept", [False, True])
def test_every_hook_runs(without_intercept):
    from causal_gym.taskset import _truth

    try:  # module moved between verifiers builds
        from verifiers.v1.utils.decorators import discover_decorated
    except ModuleNotFoundError:
        from verifiers.v1.decorators import discover_decorated

    mod, task = _load(without_intercept)
    api_present = hasattr(vf, "intercept")  # False for real on the old hosted build
    assert mod._HAS_INTERCEPT is (api_present and not without_intercept)
    without_intercept = not mod._HAS_INTERCEPT

    truth = _truth(task._env_key, task.data.task_id, task.data.family, task.data.n_rows, task.data.difficulty)
    trace = _Trace({"estimate": truth, "ci_low": truth - 0.05, "ci_high": truth + 0.05})

    for kind in ("stop", "reward", "metric"):
        hooks = discover_decorated(task, kind)
        assert hooks, f"no {kind} hooks discovered"
        for hook in hooks:
            value = asyncio.run(hook(trace))
            assert value is not None, f"{kind} hook {hook.__name__} returned None"

    interceptors = discover_decorated(task, "intercept")
    assert bool(interceptors) is (not without_intercept)
    assert mod.NUDGE_MARKER in task.data.prompt  # the nudge never depends on the interceptor API


@pytest.mark.parametrize("without_intercept", [False, True])
def test_reward_floor_and_raw_metric(without_intercept):
    from causal_gym.taskset import _truth

    _, task = _load(without_intercept)
    truth = _truth(task._env_key, task.data.task_id, task.data.family, task.data.n_rows, task.data.difficulty)
    wrong = _Trace({"estimate": truth + 5, "ci_low": truth + 4.95, "ci_high": truth + 5.05})
    assert asyncio.run(task.causal_reward(wrong)) == -1.0
    assert asyncio.run(task.reward_r0(wrong)) < -1.0
    assert asyncio.run(task.causal_reward(_Trace(None))) == 0.0


def test_submit_tool_is_discoverable_on_every_build():
    """Newer builds call `Task.toolsets()`; the hosted build only reads `tools` class attributes.

    0.1.18: declared nowhere the hosted build looks -> no `submit_answer`, every reward 0.
    0.1.19: declared per task -> one host tunnel per rollout -> Prime's 256 tunnels/hour limit.
    So on the old API it must be taskset-scoped (one shared server) and NOT also per-task.
    """
    mod, task = _load(without_intercept=False)
    ts = mod.CausalGymArmsTaskset(mod.ArmsConfig(split="eval-v1", max_tasks=1))
    if hasattr(task, "tool_servers"):  # old API
        assert [type(s).__name__ for s in ts.tool_servers()] == ["CausalGymToolset"]
        assert task.tool_servers() == [], "per-task server on hosted = one tunnel per rollout"
    else:  # new API
        assert [type(s).__name__ for s in type(task).toolsets(task.config)] == ["CausalGymToolset"]
    from causal_gym.servers.tool import CausalGymToolset

    assert hasattr(CausalGymToolset, "submit_answer")


@pytest.mark.parametrize("without_intercept", [False, True])
def test_no_submit_reward_changes_only_the_trained_reward(without_intercept):
    """Default keeps upstream behaviour (0.0). When set, a missing answer earns exactly that value,
    the raw metrics stay 0.0, and submitted answers are scored exactly as before."""
    from causal_gym.taskset import _truth

    mod, task = _load(without_intercept)
    assert task.config.no_submit_reward == 0.0
    assert asyncio.run(task.causal_reward(_Trace(None))) == 0.0

    ts = mod.CausalGymArmsTaskset(
        mod.ArmsConfig(split="eval-v1", max_tasks=1, task=mod.ArmsTaskConfig(arm="r0", no_submit_reward=-0.5))
    )
    pen = next(iter(ts.load()))
    assert asyncio.run(pen.causal_reward(_Trace(None))) == -0.5
    assert asyncio.run(pen.reward_r0(_Trace(None))) == 0.0
    assert asyncio.run(pen.reward_r1(_Trace(None))) == 0.0

    truth = _truth(pen._env_key, pen.data.task_id, pen.data.family, pen.data.n_rows, pen.data.difficulty)
    good = {"estimate": truth, "ci_low": truth - 0.05, "ci_high": truth + 0.05}
    wrong = {"estimate": truth + 5, "ci_low": truth + 4.95, "ci_high": truth + 5.05}
    assert asyncio.run(pen.causal_reward(_Trace(good))) == asyncio.run(task.causal_reward(_Trace(good)))
    assert asyncio.run(pen.causal_reward(_Trace(wrong))) == -1.0  # floor still below silence
    assert asyncio.run(pen.causal_reward(_Trace(good))) > -0.5 > asyncio.run(pen.causal_reward(_Trace(wrong)))


def _judged_task(mod, reply=None, fail=False, **cfg):
    ts = mod.CausalGymArmsTaskset(
        mod.ArmsConfig(split="eval-v1", max_tasks=1, task=mod.ArmsTaskConfig(arm="r0", no_submit_reward=-0.5, **cfg))
    )
    task = next(iter(ts.load()))
    calls = []

    async def fake(transcript):
        calls.append(transcript)
        if fail:
            raise RuntimeError("judge down")
        return reply

    task._call_judge = fake
    return task, calls


@pytest.mark.parametrize("without_intercept", [False, True])
def test_judge_bonus_is_gated_cached_and_never_fatal(without_intercept):
    from causal_gym.taskset import _truth

    mod, plain = _load(without_intercept)
    truth = _truth(plain._env_key, plain.data.task_id, plain.data.family, plain.data.n_rows, plain.data.difficulty)
    good = {"estimate": truth, "ci_low": truth - 0.05, "ci_high": truth + 0.05}
    wrong = {"estimate": truth + 5, "ci_low": truth + 4.95, "ci_high": truth + 5.05}
    base_good = asyncio.run(plain.causal_reward(_Trace(good)))

    # judge off (default): never called, reward unchanged, metrics are plain zeros
    off, calls = _judged_task(mod, reply='{"scores": [1,1,1,1,1]}')
    assert asyncio.run(off.causal_reward(_Trace(good))) == base_good and calls == []
    assert asyncio.run(off.judge_score(_Trace(good))) == 0.0

    # judge on: bonus = weight * mean(scores); metric + reward share ONE call per trace
    on, calls = _judged_task(mod, reply='noise {"scores": [1, 1, 0, 1, 0]} noise', judge_weight=0.3)
    tr = _Trace(good)
    assert asyncio.run(on.judge_score(tr)) == pytest.approx(0.6)
    assert asyncio.run(on.causal_reward(tr)) == pytest.approx(base_good + 0.3 * 0.6)
    assert asyncio.run(on.judge_scored(tr)) == 1.0 and asyncio.run(on.judge_failed(tr)) == 0.0
    assert len(calls) == 1 and "SUBMITTED ANSWER" in calls[0]
    assert asyncio.run(on.reward_r0(tr)) == base_good  # raw metric never includes the judge

    # gate: a confidently wrong answer (< 0) gets no bonus; silence gets -0.5; the REWARD calls the judge for neither
    # (the judge metrics still grade a wrong-but-submitted answer: whether the judge likes it is worth knowing)
    gate, calls = _judged_task(mod, reply='{"scores": [1,1,1,1,1]}', judge_weight=0.3)
    assert asyncio.run(gate.causal_reward(_Trace(wrong))) == -1.0
    assert asyncio.run(gate.causal_reward(_Trace(None))) == -0.5
    assert calls == []

    # failures and garbage never raise and never pay
    for kwargs in (dict(fail=True), dict(reply="I think it is fine"), dict(reply='{"scores": [1, 2, 3]}')):
        bad, _ = _judged_task(mod, judge_weight=0.3, **kwargs)
        tr = _Trace(good)
        assert asyncio.run(bad.causal_reward(tr)) == base_good
        assert asyncio.run(bad.judge_failed(tr)) == 1.0 and asyncio.run(bad.judge_scored(tr)) == 0.0


@pytest.mark.parametrize("without_intercept", [False, True])
def test_concurrent_metrics_share_one_judge_call(without_intercept):
    """The hosted scorer gathers all metrics at once, then the rewards. 0.1.22's first draft made
    three API calls per trace here; the sequential test above could not see it."""
    from causal_gym.taskset import _truth

    mod, plain = _load(without_intercept)
    truth = _truth(plain._env_key, plain.data.task_id, plain.data.family, plain.data.n_rows, plain.data.difficulty)
    good = {"estimate": truth, "ci_low": truth - 0.05, "ci_high": truth + 0.05}
    ts = mod.CausalGymArmsTaskset(
        mod.ArmsConfig(split="eval-v1", max_tasks=1, task=mod.ArmsTaskConfig(arm="r0", judge_weight=0.3))
    )
    task = next(iter(ts.load()))
    calls = []

    async def slow_judge(transcript):
        calls.append(1)
        first = len(calls) == 1  # decide BEFORE sleeping: both calls are in flight by the time either wakes
        await asyncio.sleep(0.05)  # long enough for every concurrent caller to arrive first
        return '{"scores": [1, 0, 1, 0, 1]}' if first else '{"scores": [0, 0, 0, 0, 0]}'

    task._call_judge = slow_judge

    async def score_like_the_host():
        traces = [_Trace(good), _Trace(good)]  # two rollouts of one group share the Task instance
        for k, tr in enumerate(traces):
            tr.id = f"rollout-{k}"
        metrics = await asyncio.gather(*[f(tr) for tr in traces for f in (task.judge_score, task.judge_scored, task.judge_failed)])
        rewards = await asyncio.gather(*[task.causal_reward(tr) for tr in traces])
        return metrics, rewards

    metrics, rewards = asyncio.run(score_like_the_host())
    assert len(calls) == 2, f"expected one judge call per trace, got {len(calls)}"
    assert metrics[0:3] == [pytest.approx(0.6), 1.0, 0.0]  # rollout-0: consistent triple
    assert metrics[3:6] == [0.0, 1.0, 0.0]                 # rollout-1: its own (all-zero) score
    assert rewards[0] - rewards[1] == pytest.approx(0.3 * 0.6)


def test_judge_deadline_is_total():
    mod, _ = _load(False)
    ts = mod.CausalGymArmsTaskset(
        mod.ArmsConfig(split="eval-v1", max_tasks=1, task=mod.ArmsTaskConfig(arm="r0", judge_weight=0.3, judge_timeout_s=0.05))
    )
    task = next(iter(ts.load()))

    async def hangs(transcript):
        await asyncio.sleep(5)
        return '{"scores": [1,1,1,1,1]}'

    task._call_judge = hangs
    tr = _Trace({"estimate": 0.0, "ci_low": -1.0, "ci_high": 1.0})
    assert asyncio.run(task._judge(tr)) is None
