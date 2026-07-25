"""Evaluation utilities with optional heavy dependencies loaded lazily.

Lightweight diagnostics such as publication_upgrade depend only on NumPy and
must remain importable even when PyTorch is not installed.  The public helper
functions that require PyTorch are imported only when they are requested.
"""

from __future__ import annotations

from typing import Any

__all__ = ["evaluate_graph_model", "evaluate_predictions"]


def __getattr__(name: str) -> Any:
    if name == "evaluate_graph_model":
        from .graph_metrics import evaluate_graph_model

        return evaluate_graph_model
    if name == "evaluate_predictions":
        from .metrics import evaluate_predictions

        return evaluate_predictions
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
