"""Trace data, provenance, and structured data-quality findings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


def readonly_array(values: ArrayLike, dtype: Any = np.float64) -> NDArray:
    """Snapshot a one-dimensional array using an immutable backing buffer."""
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError("Expected a one-dimensional sample array")
    return np.frombuffer(array.tobytes(), dtype=dtype)


class Direction(str, Enum):
    ANODIC = "anodic"
    CATHODIC = "cathodic"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.ANODIC else -1


class IRStatus(str, Enum):
    UNKNOWN = "unknown"
    NONE = "none"
    PARTIAL = "partial"
    FULL = "full"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class QCFlag:
    code: str
    message: str
    severity: Severity = Severity.WARNING
    source_row: int | None = None
    column: str | None = None
    value: float | None = None
    unit: str | None = None


class TraceError(ValueError):
    """A file or input error with a machine-readable location and reason."""

    def __init__(self, finding: QCFlag):
        self.finding = finding
        location = f" (row {finding.source_row})" if finding.source_row is not None else ""
        super().__init__(f"{finding.code}{location}: {finding.message}")


@dataclass(frozen=True, slots=True)
class UnitConversion:
    field: str
    source_column: str
    original_unit: str
    target_unit: str
    factor: float


@dataclass(frozen=True, slots=True)
class SourceInfo:
    path: str | None = None
    sha256: str | None = None
    file_format: str | None = None
    sheet_name: str | None = None
    delimiter: str | None = None
    encoding: str | None = None
    headers: tuple[str, ...] = ()
    raw_rows: tuple[tuple[Any, ...], ...] = ()
    conversions: tuple[UnitConversion, ...] = ()
    synthetic: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class TraceMetadata:
    reference_electrode: str | None = None
    electrode_material: str | None = None
    electrode_area_cm2: float | None = None
    scan_rate_v_s: float | None = None
    temperature_k: float | None = None
    cycle_index: int | None = None
    r_u_ohm: float | None = None
    ir_compensation_status: IRStatus = IRStatus.UNKNOWN
    ir_compensation_fraction: float | None = None
    instrument_compensation_ohm: float | None = None
    sample_state: str | None = None
    electrode_preparation: str | None = None
    reference_scale_id: str | None = None
    r_u_uncertainty_ohm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ir_compensation_status", IRStatus(self.ir_compensation_status))
        for name in ("electrode_area_cm2", "scan_rate_v_s", "temperature_k"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("r_u_ohm", "instrument_compensation_ohm", "r_u_uncertainty_ohm"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        fraction = self.ir_compensation_fraction
        if fraction is not None and not 0 <= fraction <= 1:
            raise ValueError("ir_compensation_fraction must be between zero and one")
        if self.cycle_index is not None and self.cycle_index < 1:
            raise ValueError("cycle_index is one-based")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TraceData:
    """Original measurements in canonical units, in acquisition order.

    Potential may be the instrument's already-compensated export. Invalid
    sample values are retained for QC. Neither current representation is
    synthesized here.
    """

    potential_v: FloatArray
    current_a: FloatArray | None = None
    current_density_ma_cm2: FloatArray | None = None
    time_s: FloatArray | None = None
    programmed_potential_v: FloatArray | None = None
    source_rows: IndexArray | None = None
    source: SourceInfo = field(default_factory=SourceInfo)
    metadata: TraceMetadata = field(default_factory=TraceMetadata)
    qc_flags: tuple[QCFlag, ...] = ()

    def __post_init__(self) -> None:
        if self.current_a is None and self.current_density_ma_cm2 is None:
            raise ValueError("A total current or current-density array is required")
        potential = readonly_array(self.potential_v)
        if potential.size == 0:
            raise ValueError("A trace must contain at least one measurement")
        object.__setattr__(self, "potential_v", potential)
        for name in ("current_a", "current_density_ma_cm2", "time_s", "programmed_potential_v"):
            values = getattr(self, name)
            if values is not None:
                array = readonly_array(values)
                if array.shape != potential.shape:
                    raise ValueError(f"{name} must have the same length as potential_v")
                object.__setattr__(self, name, array)
        rows = self.source_rows
        if rows is None:
            rows = np.arange(1, potential.size + 1, dtype=np.int64)
        rows = readonly_array(rows, np.int64)
        if rows.shape != potential.shape or rows[0] < 1 or np.any(np.diff(rows) <= 0):
            raise ValueError("source_rows must be positive, strictly increasing, and sample-aligned")
        object.__setattr__(self, "source_rows", rows)
        object.__setattr__(self, "qc_flags", tuple(self.qc_flags))

    @classmethod
    def from_measurements(
        cls,
        *,
        potential_v: ArrayLike,
        current_ma: ArrayLike | None = None,
        current_density_ma_cm2: ArrayLike | None = None,
        time_s: ArrayLike | None = None,
        programmed_potential_v: ArrayLike | None = None,
        metadata: TraceMetadata | None = None,
        source: SourceInfo | None = None,
    ) -> TraceData:
        return cls(
            potential_v=potential_v,
            current_a=None if current_ma is None else np.asarray(current_ma, dtype=float) / 1000,
            current_density_ma_cm2=current_density_ma_cm2,
            time_s=time_s,
            programmed_potential_v=programmed_potential_v,
            metadata=TraceMetadata() if metadata is None else metadata,
            source=SourceInfo() if source is None else source,
        )

    @property
    def current_ma(self) -> FloatArray | None:
        return None if self.current_a is None else self.current_a * 1000


def same_recorded_trace(left: TraceData, right: TraceData) -> bool:
    """Check acquisition identity using the file, worksheet and retained rows."""
    a, b = left.source, right.source
    return left is right or bool(
        a.sha256 and a.sha256 == b.sha256 and a.sheet_name == b.sheet_name
        and np.array_equal(left.source_rows, right.source_rows)
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class LSVInput:
    sample_id: str
    formulation_id: str
    trace: TraceData
    direction: Direction
    ocp_v: float | None = None
    cycle2_data: TraceData | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", Direction(self.direction))
        if self.ocp_v is not None and not isfinite(self.ocp_v):
            raise ValueError("ocp_v must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class CVTrace:
    trace_id: str
    trace: TraceData
    fc_concentration_mm: float | None = None
    replicate_id: str | None = None
    formulation_id: str | None = None
    solvent_id: str | None = None
    dilution_fraction: float | None = None
    reference_drift_bound_v: float | None = None

    def __post_init__(self) -> None:
        if self.trace.current_a is None:
            raise ValueError("CVTrace requires measured total current")
        concentration = self.fc_concentration_mm
        if concentration is not None and (not isfinite(concentration) or concentration < 0):
            raise ValueError("Fc concentration in mmol/L must be finite and nonnegative")
        if self.dilution_fraction is not None and not 0 <= self.dilution_fraction < 1:
            raise ValueError("dilution_fraction must be between zero (inclusive) and one")
        if self.reference_drift_bound_v is not None and (
            not isfinite(self.reference_drift_bound_v) or self.reference_drift_bound_v < 0
        ):
            raise ValueError("reference_drift_bound_v must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceCalibration:
    reference_electrode: str
    potential_vs_li_v: float
    uncertainty_v: float | None = None
    basis: str | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.potential_vs_li_v):
            raise ValueError("potential_vs_li_v must be finite")
        if self.uncertainty_v is not None and (
            not isfinite(self.uncertainty_v) or self.uncertainty_v < 0
        ):
            raise ValueError("uncertainty_v must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class BlankReferenceAlignment:
    """Independently measured voltage to add to the blank axis for comparison."""

    offset_blank_to_sample_v: float
    uncertainty_v: float
    basis: str

    def __post_init__(self) -> None:
        if not isfinite(self.offset_blank_to_sample_v):
            raise ValueError("Blank reference offset must be finite")
        if not isfinite(self.uncertainty_v) or self.uncertainty_v < 0:
            raise ValueError("Blank reference offset uncertainty must be finite and nonnegative")
        if not self.basis.strip():
            raise ValueError("Blank reference alignment requires an independent basis")


@dataclass(frozen=True, slots=True, kw_only=True)
class SWVData:
    net_current_trace: TraceData
    frequency_hz: float
    amplitude_v: float
    step_v: float
    formulation_id: str | None = None
    fc_concentration_mm: float | None = None

    def __post_init__(self) -> None:
        if any(not isfinite(x) or x <= 0 for x in (self.frequency_hz, self.amplitude_v, self.step_v)):
            raise ValueError("SWV frequency, amplitude, and step must be finite and positive")
        if self.fc_concentration_mm is not None and (
            not isfinite(self.fc_concentration_mm) or self.fc_concentration_mm < 0
        ):
            raise ValueError("SWV Fc concentration in mmol/L must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class CVInput:
    sample_id: str
    formulation_id: str
    traces: tuple[CVTrace, ...]
    replicate_id: str | None = None
    blank_cv: CVTrace | None = None
    concentration_series: tuple[CVTrace, ...] = ()
    swv_data: SWVData | None = None
    prior_window_v: tuple[float, float] | None = None
    reference_calibration: ReferenceCalibration | None = None
    experiment_metadata: dict[str, Any] = field(default_factory=dict)
    blank_reference_alignment: BlankReferenceAlignment | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "traces", tuple(self.traces))
        object.__setattr__(self, "concentration_series", tuple(self.concentration_series))
        object.__setattr__(self, "experiment_metadata", dict(self.experiment_metadata))
        if not self.traces:
            raise ValueError("CVInput requires at least one CV trace")
        if self.prior_window_v is not None:
            low, high = self.prior_window_v
            if not (isfinite(low) and isfinite(high) and low < high):
                raise ValueError("prior_window_v must contain increasing finite bounds")
            object.__setattr__(self, "prior_window_v", (low, high))
