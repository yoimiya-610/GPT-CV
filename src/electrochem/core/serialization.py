"""Strict, JSON-compatible conversion for models and diagnostics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np


def to_serializable(value: Any) -> Any:
    """Convert arrays, dataclasses, and flags. Represent unavailable values as null."""
    if isinstance(value, Enum):
        return to_serializable(value.value)
    if isinstance(value, np.ndarray):
        return to_serializable(value.tolist())
    if isinstance(value, np.generic):
        return to_serializable(value.item())
    if isinstance(value, float):
        return value if isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: to_serializable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON model mappings require string keys")
        return {key: to_serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_serializable(item) for item in value]
    raise TypeError(f"Unsupported value for analysis JSON: {type(value).__name__}")


def to_json(value: Any, *, indent: int | None = 2) -> str:
    return json.dumps(to_serializable(value), ensure_ascii=False, allow_nan=False, indent=indent)
