"""Generate the deterministic keyed eval-v1 manifest."""

import json
from pathlib import Path

from causal_gym.contracts import TASK_FAMILIES
from causal_gym.rng_keys import DEFAULT_EVAL_KEY, eval_task_id
from causal_gym.taskset import (
    EVAL_MANIFEST_N_ROWS_JITTER,
    N_ROWS_BY_DIFFICULTY,
    _jittered_n_rows,
    _sample_spec,
)

FAMILIES = tuple(TASK_FAMILIES)
DIFFICULTIES = tuple(N_ROWS_BY_DIFFICULTY)


def _row(index: int) -> dict:
    family = FAMILIES[index % len(FAMILIES)]
    position = index // len(FAMILIES)
    difficulty = DIFFICULTIES[position % len(DIFFICULTIES)]
    task_id = eval_task_id(family, position)
    nominal_n_rows = N_ROWS_BY_DIFFICULTY[difficulty]
    n_rows = _jittered_n_rows(
        DEFAULT_EVAL_KEY, task_id, nominal_n_rows, EVAL_MANIFEST_N_ROWS_JITTER
    )
    _sample_spec(DEFAULT_EVAL_KEY, task_id, family, n_rows, difficulty)
    return {
        "task_id": task_id,
        "family": family,
        "n_rows": n_rows,
        "difficulty": difficulty,
    }


def generate(out_path: str | Path = "eval_v1.jsonl", n: int = 500) -> None:
    """Write a deterministic, truth- and seed-free JSONL manifest."""

    if n < 0:
        raise ValueError("n must be non-negative")
    rows = []
    for index in range(n):
        rows.append(_row(index))
        _sample_spec.cache_clear()
    Path(out_path).write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )


if __name__ == "__main__":
    generate()
