"""Cross-check a fixed-dose peak pair over scan rates and independent repeats."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t

from electrochem.core import QCFlag

from .config import FcConfig
from .experiments import ExperimentTrace, levels, match_peak, regress, same_level
from .models import EvidenceState, PeakCandidate, ReplicateEvidence, ScanRateBranchFit, ScanRateEvidence, ScanRatePoint


def _matched_pair(a: PeakCandidate, c: PeakCandidate, item: ExperimentTrace,
                  *, primary: bool, config: FcConfig) -> tuple[float, float, float, float] | None:
    pa = a if primary else match_peak(a, item.peaks, config, config.peak_match_tolerance_v)
    pc = c if primary else match_peak(c, item.peaks, config, config.peak_match_tolerance_v)
    window = item.prepared.selected
    if pa is None or pc is None or window is None or not window.contains_pair(pa, pc):
        return None
    if any(peak.peak_fit is None or peak.peak_fit.potential_v is None or peak.potential_corr_v is None
           or peak.corrected_current_ma is None or peak.snr is None or peak.snr < config.minimum_peak_snr
           for peak in (pa, pc)):
        return None
    anodic, cathodic = pa.corrected_current_ma, -pc.corrected_current_ma
    delta = pa.potential_corr_v - pc.potential_corr_v
    if anodic <= 0 or cathodic <= 0 or delta <= 0:
        return None
    return anodic, cathodic, (pa.potential_corr_v + pc.potential_corr_v) / 2, delta


def _rate_fit(rates: np.ndarray, currents: np.ndarray, config: FcConfig) -> ScanRateBranchFit:
    diffusion = regress(np.sqrt(rates), currents)
    surface = regress(rates, currents)
    power = regress(np.log(rates), np.log(currents))
    exponent = interval = coefficient = error = None
    preferred = "unresolved"
    if power is not None:
        exponent = power.slope
        coefficient = float(np.exp(power.intercept))
        error = float(np.sqrt(np.mean((coefficient * rates**exponent - currents)**2)))
        if power.slope_standard_error is not None:
            cut = student_t.ppf((1 + config.scan_rate_exponent_confidence_fraction) / 2, rates.size - 2)
            half = float(cut * power.slope_standard_error)
            interval = (exponent - half, exponent + half)
    if diffusion is not None and surface is not None and interval is not None:
        dlo, slo = diffusion.loo_rmse, surface.loo_rmse
        if dlo is not None and slo is not None:
            gain = max(config.scan_rate_minimum_model_difference_ma,
                       config.scan_rate_minimum_loo_gain_fraction * max(dlo, slo))
            if (slo - dlo >= gain and abs(exponent - config.scan_rate_diffusion_target) <= config.scan_rate_exponent_tolerance
                    and interval[1] < config.scan_rate_surface_target):
                preferred = "diffusion"
            elif (dlo - slo >= gain and abs(exponent - config.scan_rate_surface_target) <= config.scan_rate_exponent_tolerance
                  and interval[0] > config.scan_rate_diffusion_target):
                preferred = "surface"
    return ScanRateBranchFit(diffusion, surface, exponent, interval, coefficient, error, preferred)


def evaluate_scan_rates(a: PeakCandidate, c: PeakCandidate, pool: tuple[ExperimentTrace, ...],
                        config: FcConfig) -> ScanRateEvidence:
    primary = pool[0]
    comparable_dose = [item for item in pool
                       if same_level(item.admission.concentration_mm, primary.admission.concentration_mm,
                                     config.level_match_relative_tolerance)]
    varied = any(item.admission.scan_rate_v_s is not None and not same_level(
        item.admission.scan_rate_v_s, primary.admission.scan_rate_v_s, config.level_match_relative_tolerance,
    ) for item in comparable_dose if item is not primary)
    if not varied:
        return ScanRateEvidence(EvidenceState.NOT_PROVIDED, (), None, None, None, None, None, ())
    accepted = [item for item in comparable_dose if item.admission.comparable]
    groups = levels(accepted, lambda item: item.admission.scan_rate_v_s, tolerance=config.level_match_relative_tolerance)
    points = []
    for speed, items in groups:
        matches = [(item.trace.trace_id, _matched_pair(a, c, item, primary=item is primary, config=config)) for item in items]
        matches = [(trace_id, values) for trace_id, values in matches if values is not None]
        if not matches:
            continue
        av, cv, midpoint, spacing = (float(value) for value in np.mean([value for _, value in matches], axis=0))
        points.append(ScanRatePoint(speed, tuple(trace_id for trace_id, _ in matches), av, -cv, midpoint, spacing, cv / av))
    points = tuple(points)
    insufficient = QCFlag("SCAN_RATE_EVIDENCE_INSUFFICIENT", "Measured scan-rate levels, span, or model discrimination are inadequate")
    midpoint_span = _span(point.midpoint_v for point in points)
    separation_span = _span(point.delta_ep_v for point in points)
    ratios_span = _span(point.current_ratio for point in points)
    if len(points) < config.minimum_scan_rates or points[-1].scan_rate_v_s / points[0].scan_rate_v_s < config.minimum_scan_rate_span_ratio:
        return ScanRateEvidence(EvidenceState.UNUSABLE, points, None, None, midpoint_span, separation_span, ratios_span,
                                (insufficient,))
    axis = np.asarray([point.scan_rate_v_s for point in points])
    anodic = _rate_fit(axis, np.asarray([point.anodic_current_ma for point in points]), config)
    cathodic = _rate_fit(axis, np.asarray([-point.cathodic_current_ma for point in points]), config)
    state = EvidenceState.UNUSABLE
    flags = (insufficient,)
    if anodic.preferred_model == cathodic.preferred_model == "diffusion":
        state, flags = EvidenceState.SUPPORTED, ()
    elif anodic.preferred_model == cathodic.preferred_model == "surface":
        state = EvidenceState.CONTRADICTED
        flags = (QCFlag("FC_SURFACE_CONTROL_POSSIBLE", "Both branches favor a surface-like scan-rate response"),)
    if midpoint_span is not None and midpoint_span > config.midpoint_stability_target_v:
        flags += (QCFlag("FC_SCAN_RATE_MIDPOINT_DRIFT", "The candidate midpoint varies across measured scan rates",
                         value=midpoint_span, unit="V"),)
    return ScanRateEvidence(state, points, anodic, cathodic, midpoint_span, separation_span, ratios_span, flags)


def _span(values) -> float | None:
    items = tuple(values)
    return max(items) - min(items) if len(items) > 1 else None


def evaluate_replicates(a: PeakCandidate, c: PeakCandidate, pool: tuple[ExperimentTrace, ...],
                        config: FcConfig) -> ReplicateEvidence:
    primary = pool[0]
    intended = [
        item for item in pool if item.admission.replicate_id is not None
        and same_level(item.admission.concentration_mm, primary.admission.concentration_mm, config.level_match_relative_tolerance)
        and same_level(item.admission.scan_rate_v_s, primary.admission.scan_rate_v_s, config.level_match_relative_tolerance)
    ]
    if len({item.admission.replicate_id for item in intended}) < config.replicate_minimum_count:
        return ReplicateEvidence(EvidenceState.NOT_PROVIDED, (), (), (), None, None)
    data = {}
    trace_ids = []
    for item in intended:
        if not item.admission.comparable:
            continue
        pair = _matched_pair(a, c, item, primary=item is primary, config=config)
        if pair is not None:
            data.setdefault(item.admission.replicate_id, []).append(pair)
            trace_ids.append(item.trace.trace_id)
    if len(data) < config.replicate_minimum_count:
        return ReplicateEvidence(EvidenceState.UNUSABLE, tuple(data), tuple(trace_ids), (), None, None)
    averages = np.asarray([np.mean(value, axis=0) for value in data.values()])
    midpoint = tuple(float(value) for value in averages[:, 2])
    spread = _span(midpoint)
    current_variation = float(np.max(np.ptp(averages[:, :2], axis=0) / np.median(averages[:, :2], axis=0)))
    verified = spread <= config.midpoint_stability_target_v and current_variation <= config.cycle_current_change_fraction
    return ReplicateEvidence(EvidenceState.SUPPORTED if verified else EvidenceState.CONTRADICTED,
                             tuple(data), tuple(trace_ids), midpoint, spread, current_variation)
