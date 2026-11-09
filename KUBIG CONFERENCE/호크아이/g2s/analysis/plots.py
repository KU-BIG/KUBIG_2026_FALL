"""Shared figure style for analysis outputs (``fig_<analysis>_<content>.png``).

Spec: repo guide §3-2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def set_style() -> None:
    """Apply the common matplotlib style."""
    raise NotImplementedError


def save_figure(fig: Any, out_dir: Path, name: str) -> Path:
    """Save ``fig`` as ``out_dir / name`` (PNG) and return the path."""
    raise NotImplementedError
