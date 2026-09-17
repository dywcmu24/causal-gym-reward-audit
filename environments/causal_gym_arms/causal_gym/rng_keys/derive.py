"""Deterministic keyed RNG derivation with independent named domains."""

import hashlib
import os

import numpy as np

DOMAINS = ("scm", "data", "messiness", "naming", "prompt", "size")

# Public and frozen so published evaluation splits remain exactly reproducible.
DEFAULT_EVAL_KEY = bytes.fromhex(
    "ca1a17a1c6e8f399b3633f018906f9b11d5884718ac52abdb4bd5e439bee8dc2"
)


def derive_streams(env_key: bytes, task_id: str) -> dict[str, np.random.Generator]:
    """Derive one reproducible SHA-256/SeedSequence stream per RNG domain."""
    if not isinstance(env_key, bytes):
        raise TypeError("env_key must be bytes")
    if not isinstance(task_id, str):
        raise TypeError("task_id must be str")
    return {
        domain: np.random.default_rng(
            np.random.SeedSequence(
                int.from_bytes(
                    hashlib.sha256(
                        env_key + domain.encode() + task_id.encode()
                    ).digest(),
                    "big",
                )
            )
        )
        for domain in DOMAINS
    }


def default_env_key(configured: str | None = None) -> bytes:
    """Return the environment override, configured hex key, or public default."""
    value = os.environ.get("CAUSAL_GYM_KEY", configured)
    if value is None:
        return DEFAULT_EVAL_KEY
    try:
        return bytes.fromhex(value)
    except ValueError as error:
        raise ValueError("CAUSAL_GYM_KEY must be hexadecimal") from error


def train_task_id(i: int, family: str | None = None) -> str:
    return f"train-{family}-{i}" if family else f"train-{i}"


def eval_task_id(family: str, i: int) -> str:
    return f"eval-v1-{family}-{i}"
