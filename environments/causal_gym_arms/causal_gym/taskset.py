import itertools
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import verifiers.v1 as vf
from causal_gym.contracts import (
    ANALYST_DEPENDENCIES,
    TASK_FAMILIES,
    CausalGymConfig,
    CausalTaskConfig,
    CausalTaskData,
)
from causal_gym.messiness import (
    DomainTemplate,
    MessinessConfig,
    apply_messiness,
    rename_for_domain,
)
from causal_gym.prompts import build_prompt, data_dictionary
from causal_gym.rng_keys import (
    default_env_key,
    derive_streams,
    train_task_id,
)
from causal_gym.scm_core import (
    SCMSpec,
    column_metadata,
    identification_certificate,
    is_null,
    sample_data,
    sample_scm,
    solvability_check,
    true_ate,
)
from causal_gym.scoring import (
    family_reward,
    observed_estimand_scale,
    reference_interval_width,
)
from causal_gym.servers.tool import CausalGymState, CausalGymToolset

EVAL_MANIFEST = Path(__file__).with_name("eval_v1.jsonl")

def _compat_kwargs(model, **kwargs):
    """Keep only the fields this verifiers build knows (hosted images may ship an older
    v1 API whose TaskTimeout/TaskResources lack some fields; extras are forbidden there)."""
    fields = getattr(model, "model_fields", {}) or {}
    return {k: v for k, v in kwargs.items() if k in fields}

N_ROWS_BY_DIFFICULTY = {"easy": 5000, "medium": 2000, "hard": 800}
TRAIN_N_ROWS_JITTER = 0.5
EVAL_MANIFEST_N_ROWS_JITTER = 0.1
MAX_SPEC_CANDIDATES = 500


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, np.iinfo(np.int64).max))


def _jittered_n_rows(
    env_key: bytes, task_id: str, nominal: int, fraction: float = TRAIN_N_ROWS_JITTER
) -> int:
    """Deterministically jitter a nominal size on the task-keyed stream."""

    delta = round(fraction * nominal)
    return int(
        derive_streams(env_key, task_id)["size"].integers(
            nominal - delta, nominal + delta + 1
        )
    )


def _matches_difficulty(spec: SCMSpec, difficulty: str) -> bool:
    if difficulty == "easy":
        return spec.meta["linear_estimand"] and len(spec.nodes) <= 8
    if difficulty == "hard":
        return len(spec.nodes) >= 10 and (
            not spec.meta["linear_estimand"]
            or spec.meta["motif"] in {"mediator", "collider"}
        )
    return not _matches_difficulty(spec, "easy") and not _matches_difficulty(
        spec, "hard"
    )


def _family_position(task_id: str) -> int:
    return int(task_id.rsplit("-", 1)[1])


def _null_category(env_key: bytes, task_id: str) -> str:
    position = _family_position(task_id)
    namespace = "train" if task_id.startswith("train-") else "eval-v1"
    cycle, slot = divmod(position, 20)
    categories = np.array(["null"] * 7 + ["hard"] * 7 + ["wide"] * 6)
    derive_streams(env_key, f"{namespace}-null_detect-mix-{cycle}")["scm"].shuffle(
        categories
    )
    return str(categories[slot])


@lru_cache
def _sample_spec(
    env_key: bytes,
    task_id: str,
    family: str,
    n_rows: int,
    difficulty: str,
) -> SCMSpec:
    rng = derive_streams(env_key, task_id)["scm"]
    category = _null_category(env_key, task_id) if family == "null_detect" else None
    want_null = category == "null" if category else bool(rng.random() < 0.1)
    scm_family = "adjustment" if family == "adjustment" else "ate"
    for _ in range(MAX_SPEC_CANDIDATES):
        spec = sample_scm(_seed(rng), scm_family)
        structural_null = is_null(spec)
        effect = abs(float(spec.meta["target_ate"]))
        matches_effect = structural_null if want_null else not structural_null
        if matches_effect and category == "hard":
            matches_effect = 0.05 <= effect <= 0.25
        elif matches_effect and category == "wide":
            matches_effect = effect > 0.25
        if not matches_effect or not _matches_difficulty(spec, difficulty):
            continue
        try:
            identification_certificate(spec)
            frame, _, rename_map = _stage(
                spec, env_key, task_id, family, n_rows, difficulty
            )
            solvability_check(spec, n_rows, frame, rename_map)
        except ValueError:
            continue
        return spec
    raise RuntimeError(f"could not generate a solvable {difficulty} {family} task")


def _difficulty(env_key: bytes, task_id: str, configured: str) -> str:
    if configured != "mixed":
        return configured
    choices = ("easy", "medium", "hard")
    return choices[
        int(derive_streams(env_key, task_id)["messiness"].integers(len(choices)))
    ]


def _messiness(difficulty: str) -> MessinessConfig:
    return {
        "easy": MessinessConfig(),
        "medium": MessinessConfig("mcar", 0.03, dup_rate=0.01),
        "hard": MessinessConfig("mar", 0.05, dup_rate=0.03, int_cast_cols=1),
    }[difficulty]


def _stage(
    spec: SCMSpec,
    env_key: bytes,
    task_id: str,
    family: str,
    n_rows: int,
    difficulty: str,
) -> tuple[pd.DataFrame, DomainTemplate, dict[str, str]]:
    streams = derive_streams(env_key, task_id)
    data_rng = streams["data"]
    frame = sample_data(spec, n_rows, data_seed=_seed(data_rng))
    frame = apply_messiness(
        frame,
        _messiness(difficulty),
        _seed(streams["messiness"]),
        protect=(spec.treatment, spec.outcome),
    )
    frame, template, rename_map = rename_for_domain(
        frame, spec.treatment, spec.outcome, _seed(streams["naming"])
    )
    frame = frame.iloc[data_rng.permutation(len(frame))].reset_index(drop=True)
    return frame, template, rename_map


def _renaming(
    spec: SCMSpec, env_key: bytes, task_id: str
) -> tuple[DomainTemplate, dict[str, str], list[str]]:
    seed = _seed(derive_streams(env_key, task_id)["naming"])
    empty = pd.DataFrame(columns=spec.nodes)
    renamed, template, rename_map = rename_for_domain(
        empty, spec.treatment, spec.outcome, seed
    )
    return template, rename_map, list(renamed.columns)


@lru_cache
def _pipeline(
    env_key: bytes,
    task_id: str,
    family: str,
    n_rows: int,
    difficulty: str,
) -> tuple[SCMSpec, pd.DataFrame, DomainTemplate, dict[str, str]]:
    spec = _sample_spec(env_key, task_id, family, n_rows, difficulty)
    frame, template, rename_map = _stage(
        spec, env_key, task_id, family, n_rows, difficulty
    )
    return spec, frame, template, rename_map


@lru_cache
def _reference_width(
    env_key: bytes, task_id: str, family: str, n_rows: int, difficulty: str
) -> float:
    spec, frame, _, rename_map = _pipeline(env_key, task_id, family, n_rows, difficulty)
    standard_error = solvability_check(spec, n_rows, frame, rename_map)[
        "standard_error"
    ]
    return reference_interval_width(standard_error)


def _truth(
    env_key: bytes, task_id: str, family: str, n_rows: int, difficulty: str
) -> float:
    return true_ate(_sample_spec(env_key, task_id, family, n_rows, difficulty))


class CausalTask(vf.Task[CausalTaskData, CausalGymState, CausalTaskConfig]):
    NEEDS_CONTAINER = True

    @property
    def _env_key(self) -> bytes:
        return default_env_key(self.config.env_key)

    @property
    def key(self) -> str:
        return self.data.task_id

    @classmethod
    def toolsets(cls, config: CausalTaskConfig) -> list[vf.Toolset]:
        return [CausalGymToolset(vf.ToolsetConfig())]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        install = await runtime.run(
            [
                "python",
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "--only-binary=:all:",
                *ANALYST_DEPENDENCIES,
            ],
            {},
        )
        if install.exit_code:
            raise RuntimeError(
                f"failed to install analyst dependencies: {install.stderr.strip()[-2000:]}"
            )
        trace.state.family = self.data.family
        trace.state.answer = None
        spec, frame, template, rename_map = _pipeline(
            self._env_key,
            self.data.task_id,
            self.data.family,
            self.data.n_rows,
            self.data.difficulty,
        )
        await runtime.write("data.csv", frame.to_csv(index=False).encode())
        await runtime.write(
            "README.md",
            data_dictionary(
                list(frame.columns),
                rename_map,
                template,
                self.data.n_rows,
                column_metadata(spec),
            ).encode(),
        )

    async def validate(self, runtime: vf.Runtime) -> bool:
        _sample_spec(
            self._env_key,
            self.data.task_id,
            self.data.family,
            self.data.n_rows,
            self.data.difficulty,
        )
        return True

    @vf.stop
    async def submitted_or_limit(self, trace: vf.Trace) -> bool:
        return trace.state.answer is not None or trace.num_turns >= 40

    @vf.reward
    async def causal_reward(self, trace: vf.Trace) -> float:
        answer = trace.state.answer
        if answer is None:
            return 0.0
        spec, frame, _, rename_map = _pipeline(
            self._env_key,
            self.data.task_id,
            self.data.family,
            self.data.n_rows,
            self.data.difficulty,
        )
        scored_answer = dict(answer)
        if self.data.family == "adjustment":
            inverse = {renamed: original for original, renamed in rename_map.items()}
            names = [str(name) for name in answer["adjustment_set"]]
            scored_answer["adjustment_set"] = (
                [inverse[name] for name in names]
                if set(names) <= set(inverse)
                else ["<invalid>"]
            )
        outcome = rename_map[spec.outcome]
        return family_reward(
            self.data.family,
            scored_answer,
            true_ate(spec),
            observed_estimand_scale(frame, outcome),
            _reference_width(
                self._env_key,
                self.data.task_id,
                self.data.family,
                self.data.n_rows,
                self.data.difficulty,
            ),
            spec,
        )

    @vf.metric
    async def ci_width(self, trace: vf.Trace) -> float:
        answer = trace.state.answer
        return (
            float("nan")
            if answer is None
            else float(answer["ci_high"]) - float(answer["ci_low"])
        )

    @vf.metric
    async def ci_covered(self, trace: vf.Trace) -> float:
        answer = trace.state.answer
        return float(
            answer is not None
            and float(answer["ci_low"])
            <= _truth(
                self._env_key,
                self.data.task_id,
                self.data.family,
                self.data.n_rows,
                self.data.difficulty,
            )
            <= float(answer["ci_high"])
        )

    @vf.metric
    async def clipped_reward(self, trace: vf.Trace) -> float:
        """Display-only lower-tail clipping; training reward stays unchanged."""

        return max(-1.0, await self.causal_reward(trace))

    @vf.metric
    async def turns_used(self, trace: vf.Trace) -> float:
        return float(trace.num_turns)


class CausalGymTaskset(vf.Taskset[CausalTask, CausalGymConfig]):
    @property
    def INFINITE(self) -> bool:
        return getattr(self, "_infinite_override", self.config.split == "train")

    @INFINITE.setter
    def INFINITE(self, value: bool) -> None:
        self._infinite_override = value

    def _task(
        self,
        idx: int,
        task_id: str,
        family: str,
        n_rows: int,
        difficulty: str,
        env_key: bytes,
    ) -> CausalTask:
        spec = _sample_spec(env_key, task_id, family, n_rows, difficulty)
        template, rename_map, columns = _renaming(spec, env_key, task_id)
        prompt_seed = _seed(derive_streams(env_key, task_id)["prompt"])
        prompt = build_prompt(
            family, template, rename_map, n_rows, columns, prompt_seed
        )
        data_kwargs = dict(
            idx=idx,
            name=task_id,
            prompt=prompt,
            image=self.config.image,
            workdir="/workspace",
            network_allow=[],
            timeout=vf.TaskTimeout(**_compat_kwargs(vf.TaskTimeout, agent=600, rollout=600, scoring=60)),
            resources=vf.TaskResources(**_compat_kwargs(vf.TaskResources, cpu=2, memory=4)),
            task_id=task_id,
            family=family,
            n_rows=n_rows,
            difficulty=difficulty,
        )
        return CausalTask(
            # Older verifiers builds forbid unknown TaskData fields (e.g. network_allow); drop them.
            CausalTaskData(**_compat_kwargs(CausalTaskData, **data_kwargs)),
            self.config.task,
        )

    def load(self) -> Iterator[CausalTask]:
        env_key = default_env_key(self.config.task.env_key)
        if self.config.split == "eval-v1":
            if (
                self.config.n_rows is not None
                or self.config.difficulty != "mixed"
                or self.config.families != TASK_FAMILIES
            ):
                raise ValueError(
                    "eval-v1 uses its frozen families, difficulties, and row counts"
                )
            for idx, line in enumerate(EVAL_MANIFEST.read_text().splitlines()):
                row = json.loads(line)
                try:
                    yield self._task(
                        idx,
                        row["task_id"],
                        row["family"],
                        row["n_rows"],
                        row["difficulty"],
                        env_key,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"frozen eval task {row['task_id']} failed to materialize "
                        f"at stored n_rows={row['n_rows']}: {exc}"
                    ) from exc
            return

        if not self.config.families:
            raise ValueError("families must not be empty")
        unknown = set(self.config.families) - set(TASK_FAMILIES)
        if unknown:
            raise ValueError(f"unknown task families: {sorted(unknown)}")
        if len(self.config.families) != len(set(self.config.families)):
            raise ValueError("families must not contain duplicates")
        for idx in itertools.count():
            family = self.config.families[idx % len(self.config.families)]
            position = idx // len(self.config.families)
            task_id = train_task_id(position, family)
            difficulty = _difficulty(env_key, task_id, self.config.difficulty)
            n_rows = self.config.n_rows or _jittered_n_rows(
                env_key, task_id, N_ROWS_BY_DIFFICULTY[difficulty]
            )
            try:
                yield self._task(
                    idx,
                    task_id,
                    family,
                    n_rows,
                    difficulty,
                    env_key,
                )
            except RuntimeError:
                continue
