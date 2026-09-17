"""Ground-truth estimand and graph oracles for SCM specifications."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .scm import (
    SCMSpec,
    _outcome_scale,
    _sample_arrays,
    _topological_order,
    sample_data,
)


def _active_parents(spec: SCMSpec, node: str) -> set[str]:
    mechanism = spec.mechanisms[node]
    active = {
        parent
        for parent, weight in zip(mechanism.parents, mechanism.weights)
        if weight != 0.0
    }
    active.update(
        name
        for left, right, weight in mechanism.interactions
        if weight != 0.0
        for name in (left, right)
    )
    if mechanism.form == "piecewise" and mechanism.below != mechanism.above:
        active.add(mechanism.threshold_parent)
    return active


def is_null(spec: SCMSpec) -> bool:
    """Return whether the structural equations contain no directed T -> Y influence."""

    children = {node: set() for node in spec.nodes}
    for child in spec.nodes:
        for parent in _active_parents(spec, child):
            children[parent].add(child)
    seen = {spec.treatment}
    stack = [spec.treatment]
    while stack:
        for child in children[stack.pop()]:
            if child == spec.outcome:
                return False
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return True


def _true_ate_analytic(spec: SCMSpec) -> float:
    """Return the linear total effect by path tracing."""

    causal_path_nodes = (
        _descendants(spec, spec.treatment) & _ancestors(spec, {spec.outcome})
    ) | {spec.outcome}
    nonlinear = [
        node for node in causal_path_nodes if spec.mechanisms[node].form != "linear"
    ]
    if nonlinear:
        raise ValueError(
            f"non-linear causal-path node(s): {', '.join(sorted(nonlinear))}"
        )
    effect = {node: 0.0 for node in spec.nodes}
    effect[spec.treatment] = 1.0
    for node in _topological_order(spec):
        if node == spec.treatment:
            continue
        mechanism = spec.mechanisms[node]
        effect[node] = sum(
            weight * effect[parent]
            for parent, weight in zip(mechanism.parents, mechanism.weights)
        )
    return float(effect[spec.outcome])


def _true_ate_mc(spec: SCMSpec, mc_samples: int, mc_seed: int) -> float:
    """Estimate the interventional contrast using common random numbers."""

    if mc_samples <= 0:
        raise ValueError("mc_samples must be positive")
    treated = _sample_arrays(spec, mc_samples, mc_seed, {spec.treatment: 1.0})[
        spec.outcome
    ]
    control = _sample_arrays(spec, mc_samples, mc_seed, {spec.treatment: 0.0})[
        spec.outcome
    ]
    return float(np.mean(treated - control))


def true_ate(spec: SCMSpec, mc_samples: int = 2_000_000, mc_seed: int = 0) -> float:
    """Return E[Y|do(T=1)] - E[Y|do(T=0)]."""

    if is_null(spec):
        return 0.0
    try:
        return _true_ate_analytic(spec)
    except ValueError:
        return _true_ate_mc(spec, mc_samples, mc_seed)


def _parents(
    spec: SCMSpec, remove_treatment_outgoing: bool = False
) -> dict[str, set[str]]:
    result = {node: set() for node in spec.nodes}
    for parent, child in spec.edges:
        if not (remove_treatment_outgoing and parent == spec.treatment):
            result[child].add(parent)
    return result


def _ancestors(spec: SCMSpec, nodes: set[str], backdoor: bool = False) -> set[str]:
    parents = _parents(spec, backdoor)
    result = set(nodes)
    stack = list(nodes)
    while stack:
        for parent in parents[stack.pop()]:
            if parent not in result:
                result.add(parent)
                stack.append(parent)
    return result


def _descendants(spec: SCMSpec, node: str) -> set[str]:
    children = {name: set() for name in spec.nodes}
    for parent, child in spec.edges:
        children[parent].add(child)
    result: set[str] = set()
    stack = list(children[node])
    while stack:
        child = stack.pop()
        if child not in result:
            result.add(child)
            stack.extend(children[child])
    return result


def _d_separated_backdoor(spec: SCMSpec, conditioned: set[str]) -> bool:
    """Test d-separation in the backdoor graph by ancestral moralization."""

    relevant = _ancestors(
        spec, {spec.treatment, spec.outcome, *conditioned}, backdoor=True
    )
    parents = _parents(spec, remove_treatment_outgoing=True)
    graph = {node: set() for node in relevant}
    for child in relevant:
        ps = parents[child] & relevant
        for parent in ps:
            graph[parent].add(child)
            graph[child].add(parent)
        for left, right in combinations(ps, 2):
            graph[left].add(right)
            graph[right].add(left)
    seen = set(conditioned)
    stack = [spec.treatment]
    while stack:
        node = stack.pop()
        if node == spec.outcome:
            return False
        if node in seen:
            continue
        seen.add(node)
        stack.extend(graph[node] - seen)
    return True


def minimal_adjustment_set(spec: SCMSpec) -> frozenset[str]:
    """Return a minimum-cardinality valid backdoor adjustment set."""

    forbidden = _descendants(spec, spec.treatment) | {spec.treatment, spec.outcome}
    candidates = tuple(node for node in spec.nodes if node not in forbidden)
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            if _d_separated_backdoor(spec, set(subset)):
                return frozenset(subset)
    raise ValueError("no valid backdoor adjustment set exists")


def _adjustment_set_within(
    spec: SCMSpec, candidates: tuple[str, ...]
) -> frozenset[str]:
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            if _d_separated_backdoor(spec, set(subset)):
                return frozenset(subset)
    raise ValueError(
        "no valid adjustment set exists within observed pre-treatment nodes"
    )


def column_metadata(spec: SCMSpec) -> dict[str, dict[str, bool]]:
    """Return agent-visible temporal labels for every observed column."""

    pre = spec.meta.get("pre_treatment")
    post = spec.meta.get("post_treatment")
    if not isinstance(pre, tuple) or not isinstance(post, tuple):
        raise TypeError(
            "spec must declare tuple pre_treatment and post_treatment metadata"
        )
    if len(set(pre)) != len(pre) or len(set(post)) != len(post):
        raise ValueError("pre/post-treatment labels must not contain duplicates")
    if set(pre) & set(post) or set(pre) | set(post) != set(spec.nodes):
        raise ValueError("pre/post-treatment labels must partition observed nodes")
    return {node: {"pre_treatment": node in pre} for node in spec.nodes}


def identification_certificate(spec: SCMSpec) -> dict:
    """Certify backdoor identification by observed pre-treatment covariates."""

    metadata = column_metadata(spec)
    if spec.treatment not in spec.nodes or spec.outcome not in spec.nodes:
        raise ValueError("treatment and outcome must be observed nodes")
    requested_estimand = str(spec.meta.get("estimand", "ate")).lower()
    if requested_estimand != "ate":
        raise ValueError(f"unsupported requested estimand: {requested_estimand}")
    _topological_order(spec)
    if set(spec.mechanisms) != set(spec.nodes):
        raise ValueError("every observed node must have exactly one mechanism")
    edge_set = set(spec.edges)
    for node, mechanism in spec.mechanisms.items():
        if any(parent not in spec.nodes for parent in mechanism.parents):
            raise ValueError("mechanism references an unobserved parent")
        if any(
            name not in mechanism.parents
            for pair in mechanism.interactions
            for name in pair[:2]
        ):
            raise ValueError("interaction references a non-parent")
        if any((parent, node) not in edge_set for parent in mechanism.parents):
            raise ValueError("mechanism parent is missing from the observed DAG")
    pre = tuple(node for node in spec.nodes if metadata[node]["pre_treatment"])
    forbidden_pre = _descendants(spec, spec.treatment) | _descendants(
        spec, spec.outcome
    )
    forbidden_pre |= {spec.treatment, spec.outcome}
    if set(pre) & forbidden_pre:
        raise ValueError("pre_treatment contains a treatment, outcome, or descendant")
    adjustment = _adjustment_set_within(spec, pre)
    return {
        "identified": True,
        "estimand": requested_estimand.upper(),
        "assumption": "conditional_ignorability",
        "adjustment_set": tuple(node for node in spec.nodes if node in adjustment),
        "pre_treatment": pre,
        "post_treatment": tuple(spec.meta["post_treatment"]),
        "all_confounders_observed": True,
    }


def estimand_scale(spec: SCMSpec) -> float:
    """Return a deterministic robust floor-bounded observational outcome scale."""

    return _outcome_scale(spec)


def _treatment_propensity(spec: SCMSpec, frame) -> np.ndarray:
    mechanism = spec.mechanisms[spec.treatment]
    if mechanism.form != "logistic":
        raise ValueError("solvability requires a logistic binary treatment mechanism")
    predictor = np.full(len(frame), mechanism.intercept, dtype=float)
    for parent, weight in zip(mechanism.parents, mechanism.weights):
        predictor += weight * frame[parent].to_numpy()
    scale: float | np.ndarray = mechanism.sigma
    if mechanism.heteroskedastic_parent is not None:
        scale = mechanism.sigma * (
            1.0
            + mechanism.heteroskedastic_scale
            * np.abs(frame[mechanism.heteroskedastic_parent].to_numpy())
        )
    if np.all(np.asarray(scale) == 0.0):
        return 1.0 / (1.0 + np.exp(-np.clip(predictor, -40.0, 40.0)))
    points, weights = np.polynomial.hermite.hermgauss(20)
    latent = predictor[:, None] + np.sqrt(2.0) * np.asarray(scale)[..., None] * points
    return (
        (1.0 / (1.0 + np.exp(-np.clip(latent, -40.0, 40.0)))) @ weights / np.sqrt(np.pi)
    )


def solvability_check(
    spec: SCMSpec,
    n_rows: int,
    frame=None,
    rename_map: dict[str, str] | None = None,
) -> dict:
    """Reject tasks that adjusted OLS cannot solve on the supplied staged frame."""

    if not isinstance(n_rows, (int, np.integer)) or n_rows <= 0:
        raise ValueError("n_rows must be a positive integer")
    certificate = identification_certificate(spec)
    adjustment = certificate["adjustment_set"]
    staged = frame is not None
    if frame is None:
        data_seed = int(
            np.random.SeedSequence(
                [int(spec.seed) % (1 << 32), int(n_rows), 13]
            ).generate_state(1)[0]
        )
        frame = sample_data(spec, int(n_rows), data_seed)
    mapping = rename_map or {node: node for node in spec.nodes}
    if set(mapping) != set(spec.nodes) or not set(mapping.values()) <= set(
        frame.columns
    ):
        raise ValueError("staged columns do not match the SCM")
    raw = frame.rename(columns={visible: node for node, visible in mapping.items()})
    required = tuple(
        dict.fromkeys(
            (
                spec.outcome,
                spec.treatment,
                *adjustment,
                *spec.mechanisms[spec.treatment].parents,
            )
        )
    )
    raw = raw.loc[:, required].dropna().drop_duplicates()
    if raw.empty:
        raise ValueError("staged frame has no complete rows")
    propensity = _treatment_propensity(spec, raw)
    weak_overlap_fraction = float(np.mean((propensity < 0.02) | (propensity > 0.98)))
    if weak_overlap_fraction > 0.10:
        raise ValueError("weak treatment overlap")

    outcome = raw[spec.outcome].to_numpy()
    outcome_variance = float(np.var(outcome, ddof=1))
    if not np.isfinite(outcome_variance) or outcome_variance <= 1e-8:
        raise ValueError("near-degenerate outcome variance")
    design = np.column_stack(
        [np.ones(len(raw)), raw[spec.treatment].to_numpy()]
        + [raw[node].to_numpy() for node in adjustment]
    )
    if len(raw) <= design.shape[1]:
        raise ValueError("too few rows for adjusted OLS")
    condition_number = float(np.linalg.cond(design))
    if not np.isfinite(condition_number) or condition_number > 1e10:
        raise ValueError("unstable OLS design")
    inverse_gram = np.linalg.inv(design.T @ design)
    coefficients = inverse_gram @ design.T @ outcome
    residuals = outcome - design @ coefficients
    meat = design.T @ (design * residuals[:, None] ** 2)
    covariance = (
        len(raw) / (len(raw) - design.shape[1]) * inverse_gram @ meat @ inverse_gram
    )
    standard_error = float(np.sqrt(covariance[1, 1]))
    if not np.isfinite(standard_error) or standard_error <= np.finfo(float).eps:
        raise ValueError("non-finite or unstable treatment standard error")
    estimate = float(coefficients[1])
    truth = true_ate(spec)
    error = abs(estimate - truth)
    if truth == 0.0:
        if error > 0.1 * np.sqrt(outcome_variance):
            raise ValueError("adjusted OLS misses structural null tolerance")
    elif error > 3.0 * standard_error:
        raise ValueError("adjusted OLS misses truth by more than three standard errors")
    return {
        "solvable": True,
        "estimate": estimate,
        "standard_error": standard_error,
        "truth": truth,
        "adjustment_set": adjustment,
        "weak_overlap_fraction": weak_overlap_fraction,
        "outcome_variance": outcome_variance,
        "condition_number": condition_number,
        "n_rows": int(n_rows),
        "analyzed_rows": len(raw),
        "staged": staged,
    }
