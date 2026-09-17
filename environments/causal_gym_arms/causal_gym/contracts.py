from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

import verifiers.v1 as vf

TASK_FAMILIES = ["ate", "adjustment", "null_detect"]
CONFIDENCE_LEVEL = 0.9
STOCK_IMAGE = "python:3.11-slim"
ANALYST_DEPENDENCIES = (
    "numpy==2.3.2",
    "pandas==2.3.2",
    "scipy==1.16.1",
    "statsmodels==0.14.5",
    "scikit-learn==1.7.1",
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estimate: FiniteFloat
    ci_low: FiniteFloat
    ci_high: FiniteFloat

    @model_validator(mode="after")
    def ordered_interval(self):
        if self.ci_low > self.ci_high:
            raise ValueError("ci_low must not exceed ci_high")
        return self


class AnswerAdjustment(Answer):
    adjustment_set: list[str]


class AnswerNull(Answer):
    effect_probability: FiniteFloat = Field(ge=0.0, le=1.0)


ANSWER_SCHEMAS: dict[str, type[BaseModel]] = {
    "ate": Answer,
    "adjustment": AnswerAdjustment,
    "null_detect": AnswerNull,
}


class CausalTaskData(vf.TaskData):
    task_id: str
    family: str
    n_rows: int
    difficulty: Literal["easy", "medium", "hard"]


class CausalTaskConfig(vf.TaskConfig):
    env_key: str | None = None
    """Hex generation key; ``CAUSAL_GYM_KEY`` takes precedence."""


class CausalGymConfig(vf.TasksetConfig):
    task: CausalTaskConfig = CausalTaskConfig()
    """Runtime task configuration, including the host-only generation key."""

    split: Literal["train", "eval-v1"] = "train"
    """Infinite training stream or finite frozen evaluation manifest."""

    n_rows: int | None = Field(None, ge=1)
    """Training row-count override; unset uses the selected difficulty tier."""

    families: list[str] = Field(default_factory=lambda: TASK_FAMILIES.copy())
    """Task families cycled by the training stream."""

    difficulty: Literal["easy", "medium", "hard", "mixed"] = "mixed"
    """Training difficulty; mixed draws a deterministic tier per task."""

    image: str = STOCK_IMAGE
    """Stock container image used for agent rollouts."""
