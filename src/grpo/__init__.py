"""Shared GRPO training utilities, with the HPC-only config imported lazily."""

from typing import Any


__all__ = [
    "GRPOConfig",
]


# trl is only installed with the hpc extra; the gpu-free modules must remain importable in
# the core development environment used by the test suite.
def __getattr__(name: str) -> Any:
    if name == "GRPOConfig":
        from src.grpo.config import GRPOConfig

        return GRPOConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
