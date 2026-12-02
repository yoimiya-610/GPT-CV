"""Synthetic case records and a measurement model shared by fixture generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from electrochem.core import CVInput, Direction, IRStatus, LSVInput, SourceInfo, TraceData, TraceMetadata
from electrochem.core.models import FloatArray, readonly_array


@dataclass(frozen=True, slots=True)
class ESWTruth:
    potential_v: FloatArray
    faradaic: FloatArray
    threshold: float
    first_onset_v: float | None
    sustained_onset_v: float | None
    local_peak_v: tuple[float, ...]
    publish_expected: bool
    expected_qc: tuple[str, ...] = ()
    expected_peak_class: str | None = None


@dataclass(frozen=True, slots=True)
class FcTruth:
    e_pa_v: float | None
    e_pc_v: float | None
    publish_expected: bool
    expected_qc: tuple[str, ...] = ()

    @property
    def midpoint_v(self) -> float | None:
        if self.e_pa_v is None or self.e_pc_v is None:
            return None
        return (self.e_pa_v + self.e_pc_v) / 2


@dataclass(frozen=True, slots=True, eq=False)
class ESWCase:
    case_id: str
    seed: int
    level: Literal["A", "B"]
    data: LSVInput
    truth: ESWTruth
    parameters: dict


@dataclass(frozen=True, slots=True, eq=False)
class FcCase:
    case_id: str
    seed: int
    level: Literal["A", "B"]
    data: CVInput
    truth: FcTruth
    parameters: dict


def simulation_metadata(**changes) -> TraceMetadata:
    values = {
        "reference_electrode": "Synthetic RE", "reference_scale_id": "synthetic-controlled-scale",
        "electrode_material": "Pt", "electrode_area_cm2": .20, "scan_rate_v_s": .05,
        "temperature_k": 298.15, "r_u_ohm": 0.0, "ir_compensation_status": IRStatus.NONE,
        "sample_state": "fresh matched synthetic aliquots", "electrode_preparation": "synthetic planar electrode",
    }
    values.update(changes)
    return TraceMetadata(**values)


def measured_trace(
    potential_v: ArrayLike, signal: ArrayLike, time_s: ArrayLike | None, metadata: TraceMetadata,
    *, density: bool = False, instrument_spike: float | None = None, invalid_current_index: int | None = None,
) -> TraceData:
    """Simulate the exported signed-current and voltage channels of an instrument."""
    potential = np.asarray(potential_v, dtype=float)
    observed = np.array(signal, dtype=float, copy=True)
    resistance = metadata.r_u_ohm or 0.0
    fraction = metadata.ir_compensation_fraction or 0.0
    instrument = metadata.instrument_compensation_ohm
    if instrument is None:
        instrument = resistance if metadata.ir_compensation_status is IRStatus.FULL else resistance * fraction
    if density and resistance != instrument and metadata.electrode_area_cm2 is None:
        raise ValueError("Synthetic density iR distortion requires a geometric electrode area")
    current_a = observed * (metadata.electrode_area_cm2 or 0.0) / 1000 if density else observed / 1000
    exported = potential + current_a * (resistance - instrument)
    if instrument_spike is not None:
        observed[-1] += instrument_spike
    if invalid_current_index is not None:
        observed[invalid_current_index] = np.nan
    measurements = {"current_density_ma_cm2": observed} if density else {"current_ma": observed}
    return TraceData.from_measurements(
        potential_v=exported, programmed_potential_v=potential, time_s=time_s,
        metadata=metadata, source=SourceInfo(file_format="simulation", synthetic=True), **measurements,
    )


def sampled_progress(span_v: float, step_v: float, rng: np.random.Generator, *, irregular: bool = False) -> FloatArray:
    if not np.isfinite(span_v) or not np.isfinite(step_v) or span_v <= 0 or step_v <= 0:
        raise ValueError("Simulation span and sample step must be finite and positive")
    steps = max(6, int(np.ceil(span_v / step_v)))
    if not irregular:
        return np.linspace(0.0, span_v, steps + 1)
    distances = rng.uniform(0.45, 1.55, steps)
    return np.r_[0.0, np.cumsum(distances)] * span_v / distances.sum()


def reference_crossings(
    potential_v: ArrayLike, faradaic: ArrayLike, threshold: float,
    *, minimum_width_v: float = .05, occupancy: float = .95, maximum_gap_v: float = .01,
    terminal_floor_fraction: float = .70,
) -> tuple[float | None, float | None]:
    """Independent noiseless threshold reference using segment-length quadrature."""
    potential, signal = np.asarray(potential_v), np.asarray(faradaic)
    x = np.abs(potential - potential[0])
    above = signal >= threshold
    dx = np.diff(x)
    change = above[:-1] != above[1:]
    step_below = np.where(above[:-1], 0.0, dx)
    fraction = np.zeros(dx.size)
    fraction[change] = (threshold - signal[:-1][change]) / np.diff(signal)[change]
    step_below[change] = dx[change] * np.where(above[:-1][change], 1 - fraction[change], fraction[change])
    entering = np.flatnonzero(~above[:-1] & above[1:])
    if not entering.size:
        return None, None
    sign = 1 if potential[-1] >= potential[0] else -1
    crossings = x[entering] + fraction[entering] * dx[entering]
    first = float(potential[0] + sign * crossings[0])
    if signal[-1] < threshold * terminal_floor_fraction:
        return first, None
    leaving = np.flatnonzero(above[:-1] & ~above[1:])
    gap_starts = x[leaving] + fraction[leaving] * dx[leaving]
    gap_ends = np.r_[crossings, x[-1]]
    next_entries = np.searchsorted(gap_ends, gap_starts, side="right").clip(max=gap_ends.size - 1)
    last_bad_gap = max(gap_starts[gap_ends[next_entries] - gap_starts > maximum_gap_v], default=-np.inf)
    later_below = np.r_[np.cumsum(step_below[::-1])[::-1], 0.0]
    # An entering interval has no below-threshold length to its right within that interval.
    for i, start in zip(entering, crossings):
        width = x[-1] - start
        if start >= last_bad_gap and width >= minimum_width_v and later_below[i + 1] <= width * (1 - occupancy):
            return first, float(potential[0] + sign * start)
    return first, None


def esw_truth(
    potential_v, faradaic, threshold: float, peak_locations_v: tuple[float, ...], as_expected: bool,
    expected_qc: tuple[str, ...] = (), expected_peak_class: str | None = None,
) -> ESWTruth:
    first, sustained = reference_crossings(potential_v, faradaic, threshold)
    return ESWTruth(readonly_array(potential_v), readonly_array(faradaic), threshold, first, sustained,
                    peak_locations_v, as_expected, expected_qc, expected_peak_class)


def peak_position(potential: FloatArray, amplitude: FloatArray) -> float:
    """Three-point extremum interpolation used exclusively for independent truth."""
    index = int(np.argmax(amplitude))
    if index == 0 or index + 1 == potential.size:
        raise ValueError("A simulated peak must be interior to its directional interval")
    offsets = potential[index - 1:index + 2] - potential[index]
    quadratic, linear, _ = np.polyfit(offsets, amplitude[index - 1:index + 2], 2)
    return float(potential[index] - linear / (2 * quadratic))
