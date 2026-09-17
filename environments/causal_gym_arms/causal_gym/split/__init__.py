"""Frozen causal-gym evaluation split."""

from .gen_split import generate
from .validate_split import validate

__all__ = ["generate", "validate"]
