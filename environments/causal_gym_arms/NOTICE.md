# Vendored upstream

`causal_gym/` in this package is an unmodified copy of `ulcompute/causal-gym` v0.1.2
(MIT, Environments Hub), vendored so the hosted installer does not need the
upstream private index. See UPSTREAM_README.md. Our changes live in `causal_gym_arms/`, plus one compatibility shim in
`causal_gym/taskset.py` (`_compat_kwargs`: TaskTimeout/TaskResources built only with fields
the installed verifiers knows, so older hosted verifiers builds do not reject them).
