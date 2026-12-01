"""Use actual acquisition order and turning samples to select CV peak-pair windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from electrochem.core import CVInput, CVTrace, Direction, QCFlag, Severity, continuous_segments, prepare_trace
from electrochem.core.models import readonly_array
from electrochem.core.scans import PreparedBranch, PreparedTrace, SignalSegment

from .config import FcConfig
from .models import CurveRole, CycleSelection, FcCurve


@dataclass(frozen=True, slots=True, eq=False)
class PeakWindow:
    cycle_index: int
    anodic: PreparedBranch
    cathodic: PreparedBranch
    complete: bool

    @property
    def support(self) -> float:
        return min(
            np.ptp(self.anodic.scan_potential_v) * np.mean(np.isfinite(self.anodic.current_a)),
            np.ptp(self.cathodic.scan_potential_v) * np.mean(np.isfinite(self.cathodic.current_a)),
        )


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCV:
    prepared: PreparedTrace
    windows: tuple[PeakWindow, ...]
    selected: PeakWindow | None
    selection: CycleSelection
    curves: tuple[FcCurve, ...]
    qc_flags: tuple[QCFlag, ...]


def primary_trace(value: CVInput, config: FcConfig) -> tuple[CVTrace | None, tuple[QCFlag, ...]]:
    if config.primary_trace_id is not None:
        matches = [item for item in value.traces if item.trace_id == config.primary_trace_id]
        if len(matches) != 1:
            return None, (QCFlag("FC_PRIMARY_TRACE_UNAVAILABLE", "The requested trace ID was missing or ambiguous",
                                 Severity.ERROR),)
        return matches[0], ()
    selected = next((item for item in value.traces if item.fc_concentration_mm is not None
                     and item.fc_concentration_mm > 0), value.traces[0])
    return selected, ()


def _peak_windows(trace: PreparedTrace) -> tuple[PeakWindow, ...]:
    windows = []
    for anodic, cathodic in zip(trace.branches[:-1], trace.branches[1:]):
        switch = anodic.source_indices[-1]
        if (
            anodic.direction is not Direction.ANODIC or cathodic.direction is not Direction.CATHODIC
            or anodic.acquisition_run != cathodic.acquisition_run or switch != cathodic.source_indices[0]
        ):
            continue
        cycle = next((item for item in trace.cycles if item.acquisition_run == anodic.acquisition_run
                      and item.start_source_index < switch <= item.end_source_index), None)
        if cycle is None:
            continue
        windows.append(PeakWindow(cycle.cycle_index, anodic, cathodic, cycle.complete))
    return tuple(windows)


def _elapsed(prepared: PreparedTrace, branch: PreparedBranch, segment: SignalSegment):
    if branch.direction is not Direction.CATHODIC:
        return None, None
    trace = prepared.trace
    indices = segment.source_indices
    vertex = branch.source_indices[0]
    if trace.time_s is not None and np.isfinite(trace.time_s[vertex]):
        time = trace.time_s[indices] - trace.time_s[vertex]
        if np.all(np.isfinite(time)) and time[0] >= 0 and np.all(np.diff(time) > 0):
            return readonly_array(time), "measured"
    rate = trace.metadata.scan_rate_v_s
    if rate is not None:
        axis = trace.potential_v if trace.programmed_potential_v is None else trace.programmed_potential_v
        x = (axis[vertex] - axis[indices]) / rate
        if np.all(np.isfinite(x)) and x[0] >= 0 and np.all(np.diff(x) > 0):
            return readonly_array(x), "scan_rate"
    return None, None


def window_curves(
    prepared: PreparedTrace, window: PeakWindow, role: CurveRole, trace_id: str, config: FcConfig,
) -> tuple[tuple[FcCurve, ...], tuple[QCFlag, ...]]:
    curves = []
    flags = []
    for branch in (window.anodic, window.cathodic):
        collection = continuous_segments(branch, "current_a", config.common.scan)
        flags.extend(collection.qc_flags)
        for index, segment in enumerate(collection.segments):
            elapsed, time_basis = _elapsed(prepared, branch, segment)
            curves.append(FcCurve(
                curve_id=f"{role}/{trace_id}/{window.cycle_index}/{branch.index}/{index}",
                role=role, direction=branch.direction, branch_index=branch.index, source_indices=segment.source_indices,
                interpolated=segment.interpolated, potential_v=segment.potential_v,
                potential_raw_v=readonly_array(prepared.trace.potential_v[segment.source_indices]),
                axis_basis=branch.axis_basis, current_ma=readonly_array(segment.values * 1000),
                total_current_ma=readonly_array(prepared.trace.current_a[segment.source_indices] * 1000),
                elapsed_from_switch_s=elapsed, time_basis=time_basis,
            ))
    return tuple(curves), tuple(flags)


def prepare_cv(
    item: CVTrace, config: FcConfig, role: CurveRole, *, desired_cycle: int | None,
    fallback: bool = False,
) -> PreparedCV:
    prepared = prepare_trace(item.trace, config.common)
    windows = _peak_windows(prepared)
    flags = list(prepared.qc_flags)
    selected = None
    reason = "No contiguous anodic-to-cathodic window"
    if desired_cycle is not None:
        selected = next((window for window in windows if window.cycle_index == desired_cycle), None)
        if selected is not None:
            reason = "Requested cycle"
        else:
            flags.append(QCFlag("FC_REQUESTED_CYCLE_UNAVAILABLE", f"Cycle {desired_cycle} has no usable anodic-to-cathodic window",
                                Severity.WARNING if fallback else Severity.ERROR))
    if selected is None and windows and (desired_cycle is None or fallback):
        pool = [window for window in windows if window.complete] or list(windows)
        if config.cycle_selection == "best_supported":
            selected = max(pool, key=lambda window: (window.support, -window.cycle_index))
            reason = "Greatest measured support among comparable windows"
        else:
            selected = next((window for window in pool if window.cycle_index == 2), pool[0])
            reason = "Second complete cycle preferred" if selected.cycle_index == 2 else "First available comparable window"
    curves = ()
    if selected is None:
        flags.append(QCFlag("FC_NO_PAIRED_BRANCHES", "No anodic branch is followed by a recorded cathodic return", Severity.ERROR))
        selection = CycleSelection(item.trace_id, None, tuple(window.cycle_index for window in windows),
                                   False, reason, None, None, None, None)
    else:
        if not selected.complete:
            flags.append(QCFlag("FC_CYCLE_INCOMPLETE", "The selected peak window is part of an incomplete recorded cycle"))
        curves, curve_flags = window_curves(prepared, selected, role, item.trace_id, config)
        flags.extend(curve_flags)
        switch = int(selected.cathodic.source_indices[0])
        selection = CycleSelection(
            item.trace_id, selected.cycle_index, tuple(window.cycle_index for window in windows), selected.complete, reason,
            switch, float(item.trace.potential_v[switch]),
            float(selected.cathodic.potential_v[0]) if np.isfinite(selected.cathodic.potential_v[0]) else None,
            float(item.trace.current_a[switch] * 1000) if np.isfinite(item.trace.current_a[switch]) else None,
        )
    return PreparedCV(prepared, windows, selected, selection, curves, tuple(flags))
