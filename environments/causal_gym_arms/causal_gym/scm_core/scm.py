"""Procedural structural-causal-model generation and sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Mechanism:
    """Serializable description of one structural equation."""

    form: Literal["linear", "interaction", "logistic", "piecewise"]
    parents: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()
    intercept: float = 0.0
    sigma: float = 1.0
    interactions: tuple[tuple[str, str, float], ...] = ()
    threshold_parent: str | None = None
    threshold: float = 0.0
    below: float = 0.0
    above: float = 0.0
    heteroskedastic_parent: str | None = None
    heteroskedastic_scale: float = 0.0

    def __post_init__(self) -> None:
        if self.form not in {"linear", "interaction", "logistic", "piecewise"}:
            raise ValueError(f"unknown mechanism form: {self.form}")
        if len(self.parents) != len(self.weights):
            raise ValueError("parents and weights must have equal lengths")
        if self.sigma < 0 or self.heteroskedastic_scale < 0:
            raise ValueError("noise scales must be non-negative")
        if self.form == "piecewise" and self.threshold_parent not in self.parents:
            raise ValueError("piecewise threshold_parent must be a parent")
        if self.heteroskedastic_parent not in (None, *self.parents):
            raise ValueError("heteroskedastic_parent must be a parent")


@dataclass(frozen=True)
class SCMSpec:
    seed: int
    family: str
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    mechanisms: dict[str, Mechanism]
    treatment: str
    outcome: str
    meta: dict


def _non_null_ate(rng: np.random.Generator) -> float:
    magnitude = (
        np.exp(rng.uniform(np.log(0.05), np.log(0.5)))
        if rng.random() < 0.65
        else rng.uniform(0.5, 3.0)
    )
    return float(magnitude if rng.random() < 0.5 else -magnitude)


def sample_scm(
    seed: int, family: str = "ate", n_nodes_range: tuple[int, int] = (4, 15)
) -> SCMSpec:
    """Generate a deterministic SCM with confounding and optional causal motifs."""

    if family not in {"ate", "adjustment"}:
        raise ValueError("family must be 'ate' or 'adjustment'")
    lo, hi = n_nodes_range
    if not (4 <= lo <= hi):
        raise ValueError("n_nodes_range must satisfy 4 <= low <= high")

    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), 0 if family == "ate" else 1])
    )
    n = int(rng.integers(lo, hi + 1))
    null = bool(rng.random() < 0.4)
    target = 0.0 if null else _non_null_ate(rng)
    adjustment = family == "adjustment"
    confounder_count = int(rng.integers(1, min(3, n - 2) + 1)) if adjustment else 1
    confounders = ("U", "V", "W")[:confounder_count]

    motif = (
        "collider"
        if adjustment
        else str(rng.choice(("linear", "mediator", "collider", "modifier")))
    )
    if null and motif in {"mediator", "modifier"}:
        motif = "linear"
    want_mediator = motif == "mediator" and n >= 4
    want_modifier = motif == "modifier" and n >= 4
    want_collider = adjustment or motif == "collider"

    reserved = [*confounders, "T"]
    if want_modifier:
        reserved.append("E")
    if want_mediator and len(reserved) + 2 <= n:
        reserved.append("M")
    reserved.append("Y")
    if want_collider and len(reserved) < n:
        reserved.append("C")
    while len(reserved) < n:
        reserved.append(f"X{len(reserved)}")
    nodes = tuple(reserved)

    mechanisms: dict[str, Mechanism] = {
        confounder: Mechanism("linear", intercept=0.0, sigma=1.0)
        for confounder in confounders
    }
    mechanisms["T"] = Mechanism(
        "logistic",
        confounders,
        (0.9 / np.sqrt(confounder_count),) * confounder_count,
        intercept=-0.1,
        sigma=0.0,
    )
    edges: list[tuple[str, str]] = [
        edge
        for confounder in confounders
        for edge in ((confounder, "T"), (confounder, "Y"))
    ]
    if not null:
        edges.append(("T", "Y"))

    mediated_effect = 0.0
    if "M" in nodes:
        mechanisms["M"] = Mechanism("linear", ("T",), (0.8,), sigma=0.8)
        edges.extend((("T", "M"), ("M", "Y")))
        mediated_effect = 0.8 * 0.7
    if "E" in nodes:
        mechanisms["E"] = Mechanism("linear", intercept=0.0, sigma=1.0)

    y_parents = (
        list(confounders)
        + (["T"] if not null else [])
        + (["M"] if "M" in nodes else [])
        + (["E"] if "E" in nodes else [])
    )
    interactions = (("T", "E", 0.8),) if want_modifier else ()
    edges.extend((p, "Y") for p in y_parents if p not in {"U", "T", "M"})

    if "C" in nodes:
        # A noisy common effect makes conditioning on C materially bias T -> Y.
        mechanisms["C"] = Mechanism("linear", ("T", "Y"), (1.5, 1.5), sigma=0.35)
        edges.extend((("T", "C"), ("Y", "C")))

    for node in nodes:
        if node in mechanisms or node == "Y":
            continue
        # Exercise the remaining supported forms without changing the estimand.
        draw = int(rng.integers(3)) if want_modifier else 0
        if draw == 0:
            parent = str(rng.choice(confounders))
            mechanisms[node] = Mechanism(
                "linear", (parent,), (float(rng.uniform(-0.7, 0.7)),), sigma=1.0
            )
            edges.append((parent, node))
        elif draw == 1:
            parent = str(rng.choice(confounders))
            mechanisms[node] = Mechanism(
                "piecewise",
                (parent,),
                (0.0,),
                sigma=0.7,
                threshold_parent=parent,
                threshold=0.0,
                below=-0.5,
                above=0.5,
            )
            edges.append((parent, node))
        else:
            parent = str(rng.choice(confounders))
            mechanisms[node] = Mechanism(
                "logistic", (parent,), (float(rng.uniform(-1.0, 1.0)),), sigma=0.0
            )
            edges.append((parent, node))

    pre_treatment = tuple(node for node in nodes if node not in {"T", "M", "Y", "C"})
    post_treatment = tuple(node for node in nodes if node not in pre_treatment)
    while True:
        y_weights = (
            [1.0 / np.sqrt(confounder_count)] * confounder_count
            + ([target - mediated_effect] if not null else [])
            + ([0.7] if "M" in nodes else [])
            + ([0.25] if "E" in nodes else [])
        )
        mechanisms["Y"] = Mechanism(
            "interaction" if interactions else "linear",
            tuple(y_parents),
            tuple(float(x) for x in y_weights),
            sigma=1.0,
            interactions=interactions,
        )
        linear_estimand = all(
            node == "T" or mechanism.form == "linear"
            for node, mechanism in mechanisms.items()
        )
        spec = SCMSpec(
            seed=int(seed),
            family=family,
            nodes=nodes,
            edges=tuple(dict.fromkeys(edges)),
            mechanisms=dict(mechanisms),
            treatment="T",
            outcome="Y",
            meta={
                "target_ate": target,
                "motif": motif,
                "linear_estimand": linear_estimand,
                "pre_treatment": pre_treatment,
                "post_treatment": post_treatment,
            },
        )
        if null or abs(target) >= 0.06 * _outcome_scale(spec):
            return spec
        target = _non_null_ate(rng)


def _topological_order(spec: SCMSpec) -> tuple[str, ...]:
    parents = {node: set() for node in spec.nodes}
    children = {node: set() for node in spec.nodes}
    for parent, child in spec.edges:
        if parent not in parents or child not in parents:
            raise ValueError("edge references an unknown node")
        parents[child].add(parent)
        children[parent].add(child)
    ready = [node for node in spec.nodes if not parents[node]]
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for child in spec.nodes:
            if child in children[node]:
                parents[child].remove(node)
                if not parents[child]:
                    ready.append(child)
    if len(order) != len(spec.nodes):
        raise ValueError("SCM edges must form a DAG")
    return tuple(order)


def _sample_arrays(
    spec: SCMSpec, n: int, seed: int, intervention: dict[str, float] | None = None
) -> dict[str, np.ndarray]:
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = np.random.default_rng(seed)
    values: dict[str, np.ndarray] = {}
    intervention = intervention or {}
    for node in _topological_order(spec):
        if node in intervention:
            values[node] = np.full(n, intervention[node], dtype=float)
            continue
        mechanism = spec.mechanisms[node]
        predictor = np.full(n, mechanism.intercept, dtype=float)
        for parent, weight in zip(mechanism.parents, mechanism.weights):
            predictor += weight * values[parent]
        if mechanism.form == "interaction":
            for left, right, weight in mechanism.interactions:
                predictor += weight * values[left] * values[right]
        elif mechanism.form == "piecewise":
            branch = values[mechanism.threshold_parent] <= mechanism.threshold
            predictor += np.where(branch, mechanism.below, mechanism.above)

        noise_scale: float | np.ndarray = mechanism.sigma
        if mechanism.heteroskedastic_parent is not None:
            noise_scale = mechanism.sigma * (
                1.0
                + mechanism.heteroskedastic_scale
                * np.abs(values[mechanism.heteroskedastic_parent])
            )
        if mechanism.form == "logistic":
            latent = predictor + rng.normal(0.0, noise_scale, n)
            probability = 1.0 / (1.0 + np.exp(-np.clip(latent, -40.0, 40.0)))
            values[node] = (rng.random(n) < probability).astype(float)
        else:
            values[node] = predictor + rng.normal(0.0, noise_scale, n)
    return values


def sample_data(spec: SCMSpec, n: int, data_seed: int) -> pd.DataFrame:
    """Ancestrally sample clean observational data in declared column order."""

    values = _sample_arrays(spec, n, data_seed)
    return pd.DataFrame({node: values[node] for node in spec.nodes})


def _outcome_scale(spec: SCMSpec) -> float:
    y = _sample_arrays(spec, 200_000, 0)[spec.outcome]
    return max(float(np.std(y)), 1e-6)
