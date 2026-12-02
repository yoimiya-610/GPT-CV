"""Compare like scans before combining boundaries or interpreting cycle decay."""

from __future__ import annotations

from dataclasses import replace
from unicodedata import normalize

import numpy as np
from scipy.optimize import linear_sum_assignment

from electrochem.core import Direction, IRStatus, QCFlag, Severity
from electrochem.core.validation import same_recorded_trace, same_trace_source

from .charge import integrate_charge
from .models import (
    ConditionCheck, CurrentMode, CycleComparison, CyclePeakComparison, ESWResult, ESWStatus, ESWWindowResult,
    QualityGrade, ReactionClass, ReactionEvent, ReactionPeak, WindowEstimate,
)


def _text(value: str | None) -> str:
    return " ".join(normalize("NFKC", value).casefold().split()) if value else ""


def condition_check(first: ESWResult, second: ESWResult, *, within_cycles: bool) -> ConditionCheck:
    cfg = first.analysis_config
    left_trace = first.diagnostics.prepared.trace
    right_trace = second.diagnostics.prepared.trace
    left, right = left_trace.metadata, right_trace.metadata
    mismatch, required, optional = [], [], []
    if left_trace.source.synthetic != right_trace.source.synthetic:
        mismatch.append("data_origin")
    text_fields = (
        ("reference_electrode", True), ("electrode_material", True), ("reference_scale_id", False),
        ("electrode_preparation", False), ("sample_state", not within_cycles),
    )
    for name, needed in text_fields:
        if within_cycles and name == "sample_state":
            continue  # State evolves by design between sequential cycles.
        a, b = _text(getattr(left, name)), _text(getattr(right, name))
        if not a or not b:
            (required if needed or name == "reference_scale_id" and (a or b) else optional).append(name)
        elif a != b:
            mismatch.append(name)
    if first.formulation_id != second.formulation_id:
        mismatch.append("formulation_id")
    if within_cycles and first.sample_id != second.sample_id:
        mismatch.append("sample_id")
    if first.current_mode != second.current_mode:
        mismatch.append("current_mode")
    if first.diagnostics.axis_basis != second.diagnostics.axis_basis:
        mismatch.append("potential_axis_basis")
    elif first.diagnostics.axis_basis == "exported" and (
        IRStatus.UNKNOWN in (left.ir_compensation_status, right.ir_compensation_status)
    ):
        required.append("ir_compensation_status")
    elif first.diagnostics.axis_basis == "exported" and left.ir_compensation_status != right.ir_compensation_status:
        mismatch.append("ir_compensation_status")
    numeric_fields = (
        ("scan_rate_v_s", True, cfg.comparison_scan_rate_fraction, True),
        ("electrode_area_cm2", first.current_mode is CurrentMode.TOTAL, cfg.comparison_area_fraction, True),
        ("temperature_k", False, cfg.comparison_temperature_tolerance_k, False),
    )
    for name, needed, tolerance, relative in numeric_fields:
        a, b = getattr(left, name), getattr(right, name)
        if a is None or b is None:
            (required if needed else optional).append(name)
        elif abs(a - b) > tolerance * (max(a, b) if relative else 1.0):
            mismatch.append(name)
    if within_cycles and left.cycle_index is not None and right.cycle_index is not None and right.cycle_index <= left.cycle_index:
        mismatch.append("cycle_index")
    return ConditionCheck(not mismatch and not required, tuple(mismatch), tuple(required), tuple(optional))


def _condition_flags(check: ConditionCheck, prefix: str) -> tuple[QCFlag, ...]:
    flags = []
    if check.mismatches:
        flags.append(QCFlag(f"{prefix}_CONDITIONS_MISMATCH", "Incompatible fields: " + ", ".join(check.mismatches)))
    if check.missing_required:
        flags.append(QCFlag(f"{prefix}_CONDITIONS_INCOMPLETE", "Required fields missing: " + ", ".join(check.missing_required)))
    if check.missing_optional:
        flags.append(QCFlag(f"{prefix}_CONDITIONS_PARTIALLY_DOCUMENTED",
                            "Optional comparison fields missing: " + ", ".join(check.missing_optional), Severity.INFO))
    return tuple(flags)


def _eligible_peaks(result: ESWResult) -> list[tuple[int, ReactionEvent, ReactionPeak]]:
    values = [(event, peak) for event in result.reaction_events for peak in event.peaks]
    return [
        (index, event, peak) for index, (event, peak) in enumerate(values)
        if peak.reaction_class in (ReactionClass.LOCAL_PEAK, ReactionClass.PASSIVATION_LIKE)
    ]


def _match_peaks(first, second, tolerance: float) -> dict[int, int]:
    if not first or not second:
        return {}
    distances = np.abs(np.subtract.outer([item[2].e_peak_v for item in first], [item[2].e_peak_v for item in second]))
    first_bounds = np.asarray([_event_bounds(item[1]) for item in first])
    second_bounds = np.asarray([_event_bounds(item[1]) for item in second])
    shared_extent = np.minimum.outer(first_bounds[:, 1], second_bounds[:, 1]) - np.maximum.outer(
        first_bounds[:, 0], second_bounds[:, 0],
    )
    eligible = (distances <= tolerance) & (shared_extent > 0)
    n_first, n_second = distances.shape
    absent = tolerance * (n_first + 1)
    costs = np.full((n_first, n_second + n_first), absent)
    costs[:, :n_second] = np.where(eligible, distances, absent * 2)
    rows, columns = linear_sum_assignment(costs)
    return {i: j for i, j in zip(rows, columns) if j < n_second and eligible[i, j]}


def _event_bounds(event: ReactionEvent) -> tuple[float, float]:
    return tuple(sorted((event.first_observed_v, event.observed_end_v)))


def _other_event_in(result: ESWResult, selected: ReactionEvent | None, low: float, high: float) -> bool:
    for event in result.reaction_events:
        if event is selected:
            continue
        a, b = _event_bounds(event)
        if min(b, high) > max(a, low):
            return True
    return False


def _charge_pair(first: ESWResult, second: ESWResult, left: ReactionEvent, right: ReactionEvent | None):
    if left.charge is None or left.charge.partial or len(left.peaks) != 1:
        return None, None
    if right is not None and (right.charge is None or right.charge.partial or len(right.peaks) != 1):
        return None, None
    low, high = _event_bounds(left)
    if right is not None:
        a, b = _event_bounds(right)
        low, high = min(low, a), max(high, b)
    if _other_event_in(first, left, low, high) or _other_event_in(second, right, low, high):
        return None, None
    right_segment = right.segment_index if right is not None else next(
        (index for index, segment in enumerate(second.diagnostics.segments)
         if min(segment.potential_v[0], segment.potential_v[-1]) <= low
         and max(segment.potential_v[0], segment.potential_v[-1]) >= high),
        None,
    )
    if right_segment is None:
        return None, None
    charge1, _ = integrate_charge(first, left.segment_index, (low, high))
    charge2, _ = integrate_charge(second, right_segment, (low, high))
    return charge1, charge2


def _peak_height(peak: ReactionPeak) -> float | None:
    return peak.corrected_peak_height_ma_cm2 if peak.corrected_peak_height_ma_cm2 is not None else peak.corrected_peak_height_ma


def compare_cycles(first: ESWResult, second: ESWResult) -> ESWResult:
    conditions = condition_check(first, second, within_cycles=True)
    if _same_record(first, second):
        conditions = replace(conditions, comparable=False, mismatches=(*conditions.mismatches, "same_recorded_scan"))
    flags = list(_condition_flags(conditions, "CYCLE"))
    comparisons = []
    unmatched = []
    shifted = None
    usable = all(
        scan.diagnostics.complete_observation
        and scan.diagnostics.selected_baseline is not None and scan.diagnostics.selected_baseline.accepted
        and not any(flag.severity is Severity.ERROR for flag in scan.qc_flags)
        for scan in (first, second)
    )
    if conditions.comparable and usable:
        if first.onset_potential_v is not None and second.onset_potential_v is not None:
            shifted = second.onset_potential_v - first.onset_potential_v
        early, late = _eligible_peaks(first), _eligible_peaks(second)
        matches = _match_peaks(early, late, first.analysis_config.cycle_peak_match_tolerance_v)
        unmatched = [item[0] for j, item in enumerate(late) if j not in matches.values()]
        for i, (index, event, peak) in enumerate(early):
            matched = late[matches[i]] if i in matches else None
            later_event = matched[1] if matched is not None else None
            charge1, charge2 = _charge_pair(first, second, event, later_event)
            attenuation = None
            if charge1 is not None and charge2 is not None and charge1.value > 0 and charge1.unit == charge2.unit:
                attenuation = 1 - charge2.value / charge1.value
            current_attenuation = peak_shift = None
            if matched is not None:
                later_peak = matched[2]
                peak_shift = later_peak.e_peak_v - peak.e_peak_v
                height1, height2 = _peak_height(peak), _peak_height(later_peak)
                if height1 is not None and height2 is not None and height1 != 0:
                    current_attenuation = 1 - abs(height2 / height1)
            comparisons.append(CyclePeakComparison(
                index, matched[0] if matched is not None else None, peak_shift, current_attenuation,
                attenuation, charge1, charge2,
            ))
        if any(
            (item.charge_attenuation_fraction if item.charge_attenuation_fraction is not None
             else item.current_attenuation_fraction or 0) >= first.analysis_config.cycle_minimum_attenuation_fraction
            for item in comparisons
        ):
            flags.append(QCFlag("REACTION_DEPLETION_POSSIBLE", "Comparable sequential scans show a decline in the localized response"))
    elif conditions.comparable:
        flags.append(QCFlag("CYCLE_DATA_UNUSABLE", "At least one scan has inadequate coverage, background, or unresolved severe QC"))
    comparison = CycleComparison(conditions, second.status, second.qc_flags, shifted, tuple(comparisons), tuple(unmatched), tuple(flags))
    attenuation_by_peak = {item.cycle1_peak_index: item.charge_attenuation_fraction for item in comparisons}
    events = []
    index = 0
    for event in first.reaction_events:
        peaks = []
        for peak in event.peaks:
            peaks.append(replace(peak, cycle2_attenuation_fraction=attenuation_by_peak.get(index)))
            index += 1
        events.append(replace(event, peaks=tuple(peaks)))
    return replace(first, reaction_events=tuple(events),
                   localized_reaction_peaks=tuple(peak for event in events for peak in event.peaks),
                   cycle_comparison=comparison, qc_flags=first.qc_flags + comparison.qc_flags)


def _window(anodic: ESWResult, cathodic: ESWResult, *, first: bool) -> tuple[WindowEstimate, QCFlag | None]:
    measured = (
        (anodic.first_onset_potential_v, cathodic.first_onset_potential_v) if first
        else (anodic.onset_potential_v, cathodic.onset_potential_v)
    )
    censored = ((anodic.first_reaction_censored, cathodic.first_reaction_censored) if first
                else (anodic.status is ESWStatus.CENSORED, cathodic.status is ESWStatus.CENSORED))
    kind = "FIRST" if first else "SUSTAINED"
    for value, is_censored, scan in zip(measured, censored, (anodic, cathodic)):
        # Inadequate terminal coverage does not invalidate an observed first event.
        first_supported = (first and value is not None and scan.status is ESWStatus.INSUFFICIENT_TAIL
                           and not any(flag.severity is Severity.ERROR for flag in scan.qc_flags))
        if (value is not None or is_censored) and scan.quality_grade is QualityGrade.FAIL and not first_supported:
            return WindowEstimate(), QCFlag(
                f"WINDOW_{kind}_QUALITY_FAILED", "A contributing directional result failed the quality floor",
            )
    endpoints = [
        value if value is not None else scan.censored_limit_v if is_censored else None
        for value, scan, is_censored in zip(measured, (anodic, cathodic), censored)
    ]
    if any(value is None for value in endpoints):
        return WindowEstimate(), None
    difference = endpoints[0] - endpoints[1]
    if any(censored):
        return WindowEstimate(lower_bound_v=difference, lower_bound_inclusive=False), None
    epsilon = max(anodic.analysis_config.common.scan.potential_epsilon_v,
                  cathodic.analysis_config.common.scan.potential_epsilon_v)
    if difference <= epsilon:
        return WindowEstimate(), QCFlag(f"WINDOW_{kind}_BOUNDARIES_INVERTED",
                                        "Measured anodic and cathodic boundaries do not delimit a positive window",
                                        value=difference, unit="V")
    return WindowEstimate(width_v=difference), None


def _same_record(first: ESWResult, second: ESWResult) -> bool:
    return same_recorded_trace(first.diagnostics.prepared.trace, second.diagnostics.prepared.trace)


def combine_window(anodic: ESWResult, cathodic: ESWResult) -> ESWWindowResult:
    if anodic.direction is not Direction.ANODIC or cathodic.direction is not Direction.CATHODIC:
        raise ValueError("Window inputs must be an anodic sweep followed by a cathodic sweep")
    conditions = condition_check(anodic, cathodic, within_cycles=False)
    first_trace = anodic.diagnostics.prepared.trace
    second_trace = cathodic.diagnostics.prepared.trace
    if _same_record(anodic, cathodic):
        conditions = replace(conditions, comparable=False, mismatches=(*conditions.mismatches, "same_recorded_scan"))
    flags = list(_condition_flags(conditions, "WINDOW"))
    first = sustained = WindowEstimate()
    if conditions.comparable:
        first, first_flag = _window(anodic, cathodic, first=True)
        sustained, sustained_flag = _window(anodic, cathodic, first=False)
        flags.extend(flag for flag in (first_flag, sustained_flag) if flag is not None)
        if same_trace_source(first_trace, second_trace):
            flags.append(QCFlag("WINDOW_SHARED_SCAN_HISTORY", "Both branches share an acquisition and may have reaction history effects"))
    return ESWWindowResult(anodic, cathodic, conditions, first, sustained, tuple(flags))
