"""Double-derive and validate every task in an eval-v1 manifest."""

import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import NormalDist

import numpy as np

from causal_gym.rng_keys import DEFAULT_EVAL_KEY, derive_streams
from causal_gym.scm_core import (
    identification_certificate,
    is_null,
    sample_data,
    solvability_check,
    true_ate,
)
from causal_gym.scoring import (
    ALPHA,
    family_reward,
    observed_estimand_scale,
    reference_interval_width,
)
from causal_gym.taskset import _pipeline, _sample_spec, _seed

from .gen_split import DIFFICULTIES, FAMILIES

KEYS = {"task_id", "family", "n_rows", "difficulty"}


def _validate_row(row: dict) -> tuple[str, bool, str, bool]:
    task_id = str(row.get("task_id", "<missing-task-id>"))
    family = str(row.get("family", ""))
    try:
        if set(row) != KEYS or family not in FAMILIES:
            raise ValueError("invalid manifest fields")
        difficulty = str(row["difficulty"])
        n_rows = int(row["n_rows"])
        if (
            difficulty not in DIFFICULTIES
            or n_rows <= 0
            or not task_id.startswith(f"eval-v1-{family}-")
        ):
            raise ValueError("invalid task identity or difficulty mapping")
        spec = _sample_spec(DEFAULT_EVAL_KEY, task_id, family, n_rows, difficulty)
        identification_certificate(spec)
        staged_spec, frame, _, rename_map = _pipeline(
            DEFAULT_EVAL_KEY, task_id, family, n_rows, difficulty
        )
        if staged_spec != spec:
            raise ValueError("staged spec does not match the certified spec")
        gate = solvability_check(spec, n_rows, frame, rename_map)
        if not gate["staged"]:
            raise ValueError("solvability gate did not inspect staged data")
        data_rng = derive_streams(DEFAULT_EVAL_KEY, task_id)["data"]
        if not np.isfinite(sample_data(spec, 1000, _seed(data_rng)).to_numpy()).all():
            raise ValueError("non-finite sample")
        first = true_ate(spec, 250_000, _seed(data_rng))
        second = true_ate(spec, 250_000, _seed(data_rng))
        if abs(first - second) > 0.03 * max(1.0, abs(first)):
            raise ValueError("ATE derivations disagree")
        truth = true_ate(spec)
        scale = observed_estimand_scale(frame, rename_map[spec.outcome])
        half_width = NormalDist().inv_cdf(1.0 - ALPHA / 2.0) * gate["standard_error"]
        answer = {
            "estimate": truth,
            "ci_low": truth - half_width,
            "ci_high": truth + half_width,
        }
        if family == "adjustment":
            answer["adjustment_set"] = list(gate["adjustment_set"])
        elif family == "null_detect":
            answer["effect_probability"] = float(truth != 0.0)
        if (
            family_reward(
                family,
                answer,
                truth,
                scale,
                reference_interval_width(gate["standard_error"]),
                spec,
            )
            <= 0.0
        ):
            raise ValueError("gold staged answer did not earn positive reward")
        return task_id, True, family, is_null(spec)
    except (KeyError, TypeError, ValueError, RuntimeError):
        return task_id, False, family, False


def _balanced(counts: Counter, labels: tuple[str, ...], n: int) -> bool:
    expected = n / len(labels)
    return all(abs(counts[label] - expected) <= 0.1 * expected for label in labels)


def validate(manifest_path: str | Path) -> dict:
    """Validate a manifest in parallel and write a report beside it."""

    path = Path(manifest_path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    results = []
    for row in rows:
        results.append(_validate_row(row))
        _pipeline.cache_clear()
        _sample_spec.cache_clear()
    family_counts = Counter(str(row.get("family", "")) for row in rows)
    difficulty_counts = Counter(str(row.get("difficulty", "")) for row in rows)
    cell_counts = Counter(
        (str(row.get("family", "")), str(row.get("difficulty", ""))) for row in rows
    )
    task_ids = [str(row.get("task_id", "<missing-task-id>")) for row in rows]
    failures = [task_id for task_id, ok, _, _ in results if not ok]
    if len(task_ids) != len(set(task_ids)):
        failures.extend(task_ids)
    if len(rows) == 500 and (
        not _balanced(family_counts, FAMILIES, len(rows))
        or not _balanced(difficulty_counts, DIFFICULTIES, len(rows))
        or not _balanced(cell_counts, tuple(product(FAMILIES, DIFFICULTIES)), len(rows))
    ):
        failures.extend(task_ids)
    null_counts = Counter(family for _, ok, family, null in results if ok and null)
    valid_counts = Counter(family for _, ok, family, _ in results if ok)
    report = {
        "n": len(rows),
        "failures": list(dict.fromkeys(failures)),
        "balance": {
            "family": {family: family_counts[family] for family in FAMILIES},
            "difficulty": {
                difficulty: difficulty_counts[difficulty] for difficulty in DIFFICULTIES
            },
            "family_difficulty": {
                f"{family}/{difficulty}": cell_counts[family, difficulty]
                for family, difficulty in product(FAMILIES, DIFFICULTIES)
            },
        },
        "null_fractions": {
            family: (
                null_counts[family] / valid_counts[family]
                if valid_counts[family]
                else 0.0
            )
            for family in FAMILIES
        },
    }
    path.with_name("validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    validate("eval_v1.jsonl")
