"""Integrate measured reaction current on the original time or scan axis."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import QCFlag, Severity

from .models import ChargeEvidence, CurrentMode, ESWResult, ReactionClass


def integrate_charge(
    result: ESWResult, segment_index: int, interval_v: tuple[float, float], *, partial: bool = False,
) -> tuple[ChargeEvidence | None, tuple[QCFlag, ...]]:
    """Map operational interval edges to acquisition coordinates before integration."""
    segment = result.diagnostics.segments[segment_index]
    trace = result.diagnostics.prepared.trace
    origin = result.diagnostics.scan_origin_v
    sign = result.direction.sign
    x = segment.normalized_potential_v
    y = segment.normalized_corrected_raw
    low, high = sorted(sign * (potential - origin) for potential in interval_v)
    epsilon = result.analysis_config.common.scan.potential_epsilon_v
    if y is None or high <= low or low < x[0] - epsilon or high > x[-1] + epsilon:
        return None, (QCFlag("CHARGE_INTERVAL_UNSUPPORTED", "Charge integration would require unsupported potential coverage"),)
    low, high = max(low, float(x[0])), min(high, float(x[-1]))
    left = max(0, np.searchsorted(x, low, side="right") - 1)
    right = min(x.size, np.searchsorted(x, high, side="left") + 1)
    domain = x[left:right]
    if domain.size < 2 or not np.all(np.isfinite(y[left:right])):
        return None, (QCFlag("CHARGE_INTERVAL_UNSUPPORTED", "No continuous corrected current covers the requested charge interval"),)
    observed = domain[(domain > low) & (domain < high)]
    coordinates = np.r_[low, observed, high]
    indices = segment.source_indices[left:right]
    signal = np.interp(coordinates, domain, y[left:right])

    measured_time = None if trace.time_s is None else trace.time_s[indices]
    if measured_time is not None and np.all(np.isfinite(measured_time)) and np.all(np.diff(measured_time) > 0):
        time_s = np.interp(coordinates, domain, measured_time)
        value = float(np.trapezoid(signal, time_s))
        basis = "time"
    elif trace.metadata.scan_rate_v_s is not None:
        raw_v = trace.potential_v[indices]
        if not np.all(np.isfinite(raw_v)) or np.any(sign * np.diff(raw_v) < -epsilon):
            return None, (QCFlag("CHARGE_RAW_AXIS_UNRELIABLE", "Original potential folds within the integration interval"),)
        raw_axis = np.interp(coordinates, domain, raw_v)
        value = float(np.sum((signal[1:] + signal[:-1]) / 2 * np.abs(np.diff(raw_axis))) / trace.metadata.scan_rate_v_s)
        basis = "raw_potential_scan_rate"
    else:
        return None, (QCFlag("CHARGE_TIME_OR_SCAN_RATE_UNAVAILABLE", "Charge requires recorded time or a declared constant scan rate"),)

    flags = ()
    if np.any(segment.interpolated[left:right]):
        flags = (QCFlag("CHARGE_INTERPOLATED_SAMPLES", "Charge includes a bounded interpolated current dropout", Severity.INFO),)
    return ChargeEvidence(
        (origin + sign * low, origin + sign * high), value,
        "mC/cm²" if result.current_mode is CurrentMode.DENSITY else "mC", basis, partial,
    ), flags


def add_event_charges(result: ESWResult) -> ESWResult:
    events = []
    significant = (ReactionClass.LOCAL_PEAK, ReactionClass.PASSIVATION_LIKE,
                   ReactionClass.OVERLAPPED, ReactionClass.TRUNCATED_EVENT, ReactionClass.SUSTAINED_REACTION)
    extra = []
    for event in result.reaction_events:
        if not event.peaks and event.reaction_class not in significant:
            events.append(event)
            continue
        partial = event.truncated or event.onset_v is None or event.end_v is None
        charge, flags = integrate_charge(result, event.segment_index, (event.first_observed_v, event.observed_end_v),
                                         partial=partial)
        peaks = event.peaks
        if len(peaks) == 1 and event.reaction_class in (ReactionClass.LOCAL_PEAK, ReactionClass.PASSIVATION_LIKE) and not partial:
            peak = peaks[0]
            peaks = (replace(peak,
                             charge_mc_cm2=charge.value if charge and charge.unit == "mC/cm²" else None,
                             charge_mc=charge.value if charge and charge.unit == "mC" else None,
                             qc_flags=peak.qc_flags + flags),)
        elif peaks:
            code = "CHARGE_PARTIAL_INTERVAL" if partial and len(peaks) == 1 else "CHARGE_EVENT_ONLY"
            note = QCFlag(code, "Only interval charge is identifiable for this truncated or composite reaction", Severity.INFO)
            flags = (*flags, note)
            peaks = tuple(replace(peak, qc_flags=peak.qc_flags + flags) for peak in peaks)
        events.append(replace(event, peaks=peaks, charge=charge, qc_flags=event.qc_flags + flags))
        extra.extend(flag for flag in flags if flag not in extra)
    return replace(result, reaction_events=tuple(events),
                   localized_reaction_peaks=tuple(peak for event in events for peak in event.peaks),
                   qc_flags=result.qc_flags + tuple(extra))
