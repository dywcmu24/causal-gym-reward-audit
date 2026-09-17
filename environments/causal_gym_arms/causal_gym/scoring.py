"""Reward v2 primitives used by the environment and audit bots."""

from collections.abc import Collection
from statistics import NormalDist

import numpy as np
import pandas as pd

from causal_gym.contracts import CONFIDENCE_LEVEL
from causal_gym.scm_core.oracle import _d_separated_backdoor

REFERENCE_COVERAGE = CONFIDENCE_LEVEL - 0.02
ALPHA = 1.0 - REFERENCE_COVERAGE
CHOSEN_K = 1.0
EFFECT_PRIOR = 13 / 20


def reference_interval_width(standard_error: float) -> float:
    if not np.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard error must be finite and positive")
    return 2.0 * NormalDist().inv_cdf((1.0 + REFERENCE_COVERAGE) / 2.0) * standard_error


def winkler_interval_score(
    ci_low: float, ci_high: float, truth: float, alpha: float = ALPHA
) -> float:
    values = np.asarray([ci_low, ci_high, truth, alpha], dtype=float)
    if not np.isfinite(values).all() or not 0 < alpha < 1 or ci_low > ci_high:
        raise ValueError(
            "finite ordered bounds and truth, with 0 < alpha < 1, are required"
        )
    penalty = (2 / alpha) * (
        ci_low - truth if truth < ci_low else truth - ci_high if truth > ci_high else 0
    )
    return float(ci_high - ci_low + penalty)


def observed_estimand_scale(data: pd.DataFrame, outcome: str) -> float:
    """Nan-ignoring population std of the staged outcome, floored at 1e-6."""

    if outcome not in data:
        raise ValueError(f"outcome column {outcome!r} is missing")
    scale = float(np.nanstd(data[outcome].to_numpy(dtype=float)))
    if not np.isfinite(scale):
        raise ValueError("outcome column has no finite scale")
    return max(scale, 1e-6)


def raw_estimand_loss(
    estimate: float,
    ci_low: float,
    ci_high: float,
    truth: float,
    reference_width: float,
    alpha: float = ALPHA,
) -> float:
    if not np.isfinite(estimate) or not np.isfinite(reference_width):
        raise ValueError("estimate and reference width must be finite")
    if reference_width <= 0:
        raise ValueError("reference width must be positive")
    width_shortfall = max(0.0, reference_width - (ci_high - ci_low))
    return (
        winkler_interval_score(ci_low, ci_high, truth, alpha)
        + 2.0 * width_shortfall
        + abs(estimate - truth)
    )


def estimand_reward(
    estimate: float,
    ci_low: float,
    ci_high: float,
    truth: float,
    scale: float,
    reference_width: float,
    k: float = CHOSEN_K,
) -> float:
    """Linear reward with a staged-SE target for the submitted interval width."""

    if not np.isfinite(scale) or not np.isfinite(k) or scale <= 0 or k <= 0:
        raise ValueError("scale and k must be finite and positive")
    loss = raw_estimand_loss(estimate, ci_low, ci_high, truth, reference_width)
    return 1.0 - loss / (k * scale)


def effect_probability_reward(probability: float, effect_exists: bool) -> float:
    """Prior-baselined Brier skill; the disclosed 65% prior has mean zero."""

    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("effect probability must be finite and between zero and one")
    outcome = float(effect_exists)
    return 1.0 - (probability - outcome) ** 2 / (EFFECT_PRIOR * (1.0 - EFFECT_PRIOR))


def adjustment_score(submitted: Collection[str], spec) -> float:
    """Score any valid pre-treatment backdoor set."""

    submitted_set = set(submitted)
    pre_treatment = set(spec.meta["pre_treatment"])
    if not submitted_set <= pre_treatment or not _d_separated_backdoor(
        spec, submitted_set
    ):
        return 0.0
    return 1.0


def family_reward(
    family: str,
    answer: dict,
    truth: float,
    scale: float,
    reference_width: float,
    spec=None,
    k: float = CHOSEN_K,
) -> float:
    reward = estimand_reward(
        answer["estimate"],
        answer["ci_low"],
        answer["ci_high"],
        truth,
        scale,
        reference_width,
        k,
    )
    if family == "adjustment":
        if spec is None:
            raise ValueError("adjustment scoring requires the SCM spec")
        return 0.7 * reward + 0.3 * adjustment_score(answer["adjustment_set"], spec)
    if family == "null_detect":
        classification = effect_probability_reward(
            answer["effect_probability"], truth != 0.0
        )
        return 0.9 * reward + 0.1 * classification
    return reward
