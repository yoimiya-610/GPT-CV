"""Use actual acquisition order and turning samples to select CV peak-pair windows."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from electrochem.core import CVInput, CVTrace, Direction, QCFlag, Severity, continuous_segments, prepare_trace
from electrochem.core.models import readonly_array
from electrochem.core.scans import CVCycle, PreparedBranch, PreparedTrace, SignalSegment

from .config import FcConfig
from .models import CurveRole, CycleSelection, FcCurve, PeakCandidate


@dataclass(frozen=True, slots=True, eq=False)
class PeakWindow:
    cycle_index: int
    first: PreparedBranch
    second: PreparedBranch
    complete: bool

    def contains_pair(self, anodic: PeakCandidate, cathodic: PeakCandidate) -> bool:
        """Check that the peaks belong to this window in acquisition order."""
        first, second = (anodic, cathodic) if self.first.direction is Direction.ANODIC else (cathodic, anodic)
        return (
            first.branch_index == self.first.index and second.branch_index == self.second.index
            and self.first.source_indices[0] <= first.source_index <= self.first.source_indices[-1]
            and self.second.source_indices[0] <= second.source_index <= self.second.source_indices[-1]
            and first.source_index < second.source_index
        )

    @property
    def support(self) -> float:
        return min(np.ptp(branch.scan_potential_v) * np.mean(np.isfinite(branch.current_a))
                   for branch in (self.first, self.second))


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


def _clip_branch(branch: PreparedBranch, cycle: CVCycle) -> PreparedBranch:
    start = int(np.searchsorted(branch.source_indices, cycle.start_source_index))
    end = int(np.searchsorted(branch.source_indices, cycle.end_source_index, side="right"))
    if start == 0 and end == branch.source_indices.size:
        return branch
    samples = slice(start, end)
    channels = (
        "source_indices", "source_rows", "potential_raw_v", "potential_corr_v", "potential_v",
        "scan_potential_v", "current_a", "current_density_ma_cm2", "time_s",
    )
    return replace(branch, **{name: values[samples] for name in channels if (values := getattr(branch, name)) is not None})


def _peak_windows(trace: PreparedTrace) -> tuple[PeakWindow, ...]:
    windows = []
    for cycle in trace.cycles:
        branches = [_clip_branch(trace.branches[index], cycle) for index in cycle.branch_indexes]
        pairs = [
            PeakWindow(cycle.cycle_index, first, second, cycle.complete)
            for first, second in zip(branches, branches[1:])
            if first.source_indices.size >= 2 and second.source_indices.size >= 2
            and first.direction is not second.direction and first.source_indices[-1] == second.source_indices[0]
        ]
        if pairs:
            windows.append(max(pairs, key=lambda pair: pair.support))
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
    for branch in (window.first, window.second):
        collection = continuous_segments(branch, "current_a", config.common.scan)
        flags.extend(collection.qc_flags)
        for index, segment in enumerate(collection.segments):
            elapsed, time_basis = _elapsed(prepared, branch, segment) if branch is window.second else (None, None)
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
    reason = "No contiguous pair of opposite sweep directions"
    if desired_cycle is not None:
        selected = next((window for window in windows if window.cycle_index == desired_cycle), None)
        if selected is not None:
            reason = "Requested cycle"
        else:
            flags.append(QCFlag("FC_REQUESTED_CYCLE_UNAVAILABLE", f"Cycle {desired_cycle} has no usable pair of opposite sweeps",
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
        flags.append(QCFlag("FC_NO_PAIRED_BRANCHES", "No opposite sweeps share a recorded turning point", Severity.ERROR))
        selection = CycleSelection(item.trace_id, None, tuple(window.cycle_index for window in windows),
                                   False, reason, None, None, None, None)
    else:
        if not selected.complete:
            flags.append(QCFlag("FC_CYCLE_INCOMPLETE", "The selected peak window is part of an incomplete recorded cycle"))
        curves, curve_flags = window_curves(prepared, selected, role, item.trace_id, config)
        flags.extend(curve_flags)
        switch = int(selected.second.source_indices[0])
        selection = CycleSelection(
            item.trace_id, selected.cycle_index, tuple(window.cycle_index for window in windows), selected.complete, reason,
            switch, float(item.trace.potential_v[switch]),
            float(selected.second.potential_v[0]) if np.isfinite(selected.second.potential_v[0]) else None,
            float(item.trace.current_a[switch] * 1000) if np.isfinite(item.trace.current_a[switch]) else None,
        )
    return PreparedCV(prepared, windows, selected, selection, curves, tuple(flags))
