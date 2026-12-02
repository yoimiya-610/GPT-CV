"""Validated defaults shared by ESW and Fc preprocessing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from types import MappingProxyType

import yaml

TRACE_FIELDS = ("potential", "current", "current_density", "time", "programmed_potential")


class _UniqueKeyLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self._checked_mappings = set()

    def flatten_mapping(self, node):
        if node not in self._checked_mappings:
            self._checked_mappings.add(node)
            keys = set()
            for key_node, _ in node.value:
                if key_node.tag in ("tag:yaml.org,2002:merge", "tag:yaml.org,2002:value"):
                    key = key_node.value
                else:
                    key = self.construct_object(key_node)
                try:
                    if key in keys:
                        raise yaml.constructor.ConstructorError(
                            "while reading this mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark,
                        )
                    keys.add(key)
                except TypeError as error:
                    raise yaml.constructor.ConstructorError(
                        "while reading this mapping", node.start_mark, "invalid mapping key", key_node.start_mark,
                    ) from error
        return super().flatten_mapping(node)


def read_yaml(path: str | Path):
    """Read safe YAML or JSON and report duplicate keys with their location."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        return yaml.load(stream, Loader=_UniqueKeyLoader)


def _require_positive(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class ImportConfig:
    column_map: Mapping[str, str] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)
    delimiter: str | None = None
    encoding: str = "utf-8-sig"
    sheet_name: str | None = None
    header_row: int = 1
    decimal_separator: str = "."

    def __post_init__(self) -> None:
        for name in ("column_map", "units"):
            mapping = getattr(self, name)
            if not isinstance(mapping, Mapping):
                raise ValueError(f"{name} must be a mapping")
            unknown = set(mapping) - set(TRACE_FIELDS)
            if unknown:
                raise ValueError(f"Unknown trace fields in {name}: {sorted(map(str, unknown))}")
            if any(not isinstance(value, str) or not value.strip() for value in mapping.values()):
                raise ValueError(f"{name} values must be nonempty strings")
            object.__setattr__(self, name, MappingProxyType(dict(mapping)))
        if self.delimiter not in (None, ",", ";", "\t", "|", "whitespace"):
            raise ValueError("Unsupported delimiter")
        if not isinstance(self.header_row, int) or isinstance(self.header_row, bool) or self.header_row < 1:
            raise ValueError("header_row must be a positive integer")
        if self.decimal_separator not in (".", ","):
            raise ValueError("decimal_separator must be '.' or ','")


@dataclass(frozen=True, slots=True)
class ScanConfig:
    potential_epsilon_v: float = 1e-7
    minimum_reversal_span_v: float = 0.010
    minimum_reversal_steps: int = 3
    maximum_missing_points: int = 1
    maximum_interpolation_gap_v: float = 0.005
    maximum_gap_factor: float = 8.0
    cycle_closure_tolerance_v: float = 0.010
    maximum_current_disagreement_fraction: float = 0.05
    current_consistency_floor_a: float = 1e-8

    def __post_init__(self) -> None:
        _require_positive(
            potential_epsilon_v=self.potential_epsilon_v,
            minimum_reversal_span_v=self.minimum_reversal_span_v,
            maximum_interpolation_gap_v=self.maximum_interpolation_gap_v,
            maximum_gap_factor=self.maximum_gap_factor,
            cycle_closure_tolerance_v=self.cycle_closure_tolerance_v,
            current_consistency_floor_a=self.current_consistency_floor_a,
            maximum_current_disagreement_fraction=self.maximum_current_disagreement_fraction,
        )
        if not isinstance(self.minimum_reversal_steps, int) or isinstance(self.minimum_reversal_steps, bool) or self.minimum_reversal_steps < 1:
            raise ValueError("minimum_reversal_steps must be a positive integer")
        if not isinstance(self.maximum_missing_points, int) or isinstance(self.maximum_missing_points, bool) or self.maximum_missing_points < 0:
            raise ValueError("maximum_missing_points must be a nonnegative integer")
        if self.minimum_reversal_span_v <= self.potential_epsilon_v or self.maximum_gap_factor <= 1:
            raise ValueError("Reversal span must exceed epsilon and maximum_gap_factor must exceed one")
        if self.maximum_current_disagreement_fraction > 1:
            raise ValueError("maximum_current_disagreement_fraction must not exceed one")


@dataclass(frozen=True, slots=True)
class IRConfig:
    high_ir_drop_v: float = 0.15
    maximum_backtrack_fraction: float = 0.02
    maximum_backtrack_v: float = 0.010
    maximum_duplicate_fraction: float = 0.10
    maximum_span_distortion_fraction: float = 0.25

    def __post_init__(self) -> None:
        _require_positive(
            high_ir_drop_v=self.high_ir_drop_v,
            maximum_backtrack_v=self.maximum_backtrack_v,
        )
        for name in (
            "maximum_backtrack_fraction",
            "maximum_duplicate_fraction",
            "maximum_span_distortion_fraction",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one")


@dataclass(frozen=True, slots=True)
class SignalConfig:
    sg_window_v: float = 0.020
    sg_polyorder: int = 3
    # Keep near-uniform sampling on its actual coordinates if it exceeds this tolerance.
    uniform_spacing_rtol: float = 1e-7
    robust_huber_c: float = 1.345
    robust_max_iterations: int = 50
    robust_tolerance: float = 1e-9
    peak_top_fraction: float = 0.90
    peak_fit_maximum_width_v: float = 0.040
    peak_fit_minimum_points: int = 5
    peak_fit_maximum_relative_rmse: float = 0.05
    peak_fit_maximum_shift_v: float = 0.002

    def __post_init__(self) -> None:
        _require_positive(
            sg_window_v=self.sg_window_v,
            uniform_spacing_rtol=self.uniform_spacing_rtol,
            robust_huber_c=self.robust_huber_c,
            robust_tolerance=self.robust_tolerance,
            peak_fit_maximum_width_v=self.peak_fit_maximum_width_v,
            peak_fit_maximum_relative_rmse=self.peak_fit_maximum_relative_rmse,
            peak_fit_maximum_shift_v=self.peak_fit_maximum_shift_v,
        )
        if not 0 < self.peak_top_fraction < 1:
            raise ValueError("peak_top_fraction must be strictly between zero and one")
        for name, minimum in (("sg_polyorder", 2), ("robust_max_iterations", 1), ("peak_fit_minimum_points", 3)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class CommonConfig:
    import_config: ImportConfig = field(default_factory=ImportConfig)
    scan: ScanConfig = field(default_factory=ScanConfig)
    ir: IRConfig = field(default_factory=IRConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)


_CONFIG_SECTIONS = {
    "import_config": ImportConfig,
    "scan": ScanConfig,
    "ir": IRConfig,
    "signal": SignalConfig,
}


def load_common_config(path: str | Path) -> CommonConfig:
    """Load a partial YAML override and reject unknown or malformed options."""
    content = read_yaml(path)
    if content is None:
        return CommonConfig()
    if not isinstance(content, dict):
        raise ValueError("Common configuration must be a mapping")
    unknown = set(content) - set(_CONFIG_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown common configuration sections: {sorted(map(str, unknown))}")
    sections = {}
    for name, overrides in content.items():
        if not isinstance(overrides, dict):
            raise ValueError(f"{name} configuration must be a mapping")
        unknown = set(overrides) - {item.name for item in fields(_CONFIG_SECTIONS[name])}
        if unknown:
            raise ValueError(f"Unknown {name} options: {sorted(map(str, unknown))}")
        try:
            sections[name] = _CONFIG_SECTIONS[name](**overrides)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid {name} configuration: {error}") from error
    return CommonConfig(**sections)
