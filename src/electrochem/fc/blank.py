"""Validate and compare independently compensated blank and spiked branches."""

from __future__ import annotations

from dataclasses import replace
from unicodedata import normalize

import numpy as np

from electrochem.core import CVInput, CVTrace, Direction, QCFlag, Severity, detect_peaks, mad_sigma
from electrochem.core.models import readonly_array
from electrochem.core.validation import same_recorded_trace

from .config import FcConfig
from .cycles import PreparedCV
from .models import BlankComparison, DifferentialCurve, FcCurve, PeakCandidate


def _label(text: str | None) -> str:
    return " ".join(normalize("NFKC", text).casefold().split()) if text else ""


def compare_blank(
    value: CVInput, spiked: CVTrace, sample_cv: PreparedCV, blank_cv: PreparedCV | None, config: FcConfig,
) -> BlankComparison:
    blank = value.blank_cv
    if blank is None or blank_cv is None:
        return BlankComparison(False, False, (), (), None, None, ())
    a, b = spiked.trace.metadata, blank.trace.metadata
    mismatch, missing, flags = [], [], []
    if spiked.trace.source.synthetic != blank.trace.source.synthetic:
        mismatch.append("data_origin")
    alignment = value.blank_reference_alignment
    if alignment is not None:
        if (abs(alignment.offset_blank_to_sample_v) > config.blank_maximum_reference_shift_v
                or alignment.uncertainty_v > config.blank_maximum_reference_uncertainty_v):
            mismatch.append("independent_reference_alignment")
            flags.append(QCFlag("REFERENCE_DRIFT", "Independent alignment exceeds configured voltage or uncertainty limits",
                                Severity.ERROR, value=alignment.offset_blank_to_sample_v, unit="V"))
            alignment = None
        elif alignment.offset_blank_to_sample_v:
            flags.append(QCFlag("REFERENCE_DRIFT_CORRECTED", "Independent correction applied to blank comparison coordinates",
                                Severity.INFO, value=alignment.offset_blank_to_sample_v, unit="V"))

    for name in ("reference_electrode", "electrode_material", "electrode_preparation", "sample_state"):
        left, right = _label(getattr(a, name)), _label(getattr(b, name))
        if not left or not right:
            missing.append(name)
        elif left != right:
            mismatch.append(name)
    if a.reference_scale_id != b.reference_scale_id and alignment is None:
        field = "reference_scale_id"
        if not a.reference_scale_id or not b.reference_scale_id:
            missing.append(field)
        else:
            mismatch.append(field)
            flags.append(QCFlag("REFERENCE_DRIFT", "Blank and spike carry different reference-scale identifiers"))
    if any(item.formulation_id is not None and _label(item.formulation_id) != _label(value.formulation_id)
           for item in (spiked, blank)):
        mismatch.append("formulation_id")
    if not spiked.solvent_id or not blank.solvent_id:
        missing.append("solvent_id")
    elif _label(spiked.solvent_id) != _label(blank.solvent_id):
        mismatch.append("solvent_id")
    if spiked.fc_concentration_mm is None:
        missing.append("spiked_fc_concentration")
    elif spiked.fc_concentration_mm <= 0:
        mismatch.append("spiked_fc_concentration")
    if blank.fc_concentration_mm is None:
        missing.append("blank_fc_concentration")
    elif blank.fc_concentration_mm != 0:
        mismatch.append("blank_fc_concentration")
    if same_recorded_trace(spiked.trace, blank.trace):
        mismatch.append("shared_acquisition")

    numeric = (
        ("scan_rate_v_s", a.scan_rate_v_s, b.scan_rate_v_s, config.blank_scan_rate_tolerance, True),
        ("electrode_area_cm2", a.electrode_area_cm2, b.electrode_area_cm2, config.blank_area_tolerance, True),
        ("temperature_k", a.temperature_k, b.temperature_k, config.blank_temperature_tolerance_k, False),
        ("dilution_fraction", spiked.dilution_fraction, blank.dilution_fraction, config.blank_dilution_tolerance, False),
    )
    for name, left, right, tolerance, relative in numeric:
        if left is None or right is None:
            missing.append(name)
        elif abs(left - right) > tolerance * (max(left, right) if relative else 1.0):
            mismatch.append(name)
    if sample_cv.selection.cycle_index != blank_cv.selection.cycle_index:
        mismatch.append("cycle_index")
    if (sample_cv.selected is not None and blank_cv.selected is not None
            and sample_cv.selected.first.direction is not blank_cv.selected.first.direction):
        mismatch.append("sweep_order")
    sample_switch, blank_switch = sample_cv.selection.switch_analysis_v, blank_cv.selection.switch_analysis_v
    if sample_switch is None or blank_switch is None:
        missing.append("switching_potential")
    elif abs(sample_switch - blank_switch - (0.0 if alignment is None else alignment.offset_blank_to_sample_v)) > config.blank_switch_potential_tolerance_v:
        mismatch.append("switching_potential")
    if not sample_cv.selection.complete or not blank_cv.selection.complete:
        missing.append("complete_cycle")
    bases = [{curve.axis_basis for curve in cv.curves} for cv in (sample_cv, blank_cv)]
    if bases[0] != bases[1]:
        mismatch.append("potential_axis_basis")
    elif bases[0] != {"ir_corrected"}:
        missing.append("verified_ir_correction")
    if any(flag.severity is Severity.ERROR for cv in (sample_cv, blank_cv) for flag in cv.qc_flags):
        mismatch.append("trace_quality")
    if any(flag.code == "HIGH_IR_DROP" for flag in blank_cv.qc_flags):
        missing.append("blank_low_ohmic_drop_support")
        flags.append(QCFlag("HIGH_IR_DROP", "The blank scan has a large remaining ohmic correction",
                            value=blank_cv.prepared.ir.max_abs_remaining_drop_v, unit="V"))
    resistance_change = None
    if a.r_u_ohm is None or b.r_u_ohm is None:
        missing.append("r_u_ohm")
    else:
        resistance_change = a.r_u_ohm - b.r_u_ohm
        limit = max(config.blank_ru_absolute_tolerance_ohm,
                    config.blank_ru_relative_tolerance * max(a.r_u_ohm, b.r_u_ohm))
        if abs(resistance_change) > limit:
            flags.append(QCFlag("BLANK_RESISTANCE_CHANGE", "Blank and spike have materially different solution resistance",
                                value=resistance_change, unit="ohm"))
            # With two valid measured corrections, still produce a diagnostic
            # difference, but require additional evidence before qualification.
            missing.append("matched_solution_resistance")

    if mismatch:
        flags.append(QCFlag("BLANK_MISMATCH", "Incompatible blank fields: " + ", ".join(mismatch)))
    if missing:
        flags.append(QCFlag("BLANK_METADATA_INCOMPLETE", "Unverified blank fields: " + ", ".join(missing)))
    return BlankComparison(True, not mismatch and not missing, tuple(mismatch), tuple(missing),
                           resistance_change, alignment, tuple(flags))


def _difference(sample: FcCurve, blank: FcCurve, offset: float, config: FcConfig) -> DifferentialCurve | None:
    sign = sample.direction.sign
    xa = sign * sample.potential_v
    xb = sign * (blank.potential_v + offset)
    lower, upper = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    use = (xa >= lower) & (xa <= upper)
    if upper - lower < config.blank_minimum_common_width_v or np.count_nonzero(use) < config.blank_minimum_points:
        return None
    common = xa[use]
    bounds = np.searchsorted(xb, common).clip(0, xb.size - 1)
    # Exclude support imported from a dropout on either physical track.
    exact = np.isclose(common, xb[bounds], rtol=0, atol=config.common.scan.potential_epsilon_v)
    blink = blank.interpolated[bounds] | (~exact & blank.interpolated[(bounds - 1).clip(0)])
    difference_mask = sample.interpolated[use] | blink
    blank_current = np.interp(common, xb, blank.current_ma)
    difference = FcCurve(
        f"difference/{sample.curve_id}/{blank.curve_id}", "difference", sample.direction, sample.branch_index,
        readonly_array(sample.source_indices[use], np.int64), readonly_array(difference_mask, np.bool_),
        readonly_array(sample.potential_v[use]), readonly_array(sample.potential_raw_v[use]), sample.axis_basis,
        readonly_array(sample.current_ma[use] - blank_current), readonly_array(sample.total_current_ma[use]),
        None if sample.elapsed_from_switch_s is None else readonly_array(sample.elapsed_from_switch_s[use]),
        sample.time_basis,
    )
    return DifferentialCurve(difference, blank.curve_id, sample.curve_id, readonly_array(blank_current),
                             (float(sign * lower), float(sign * upper)))


def differences(
    sample: PreparedCV, blank: PreparedCV | None, comparison: BlankComparison, config: FcConfig,
) -> tuple[tuple[DifferentialCurve, ...], BlankComparison]:
    if blank is None or comparison.incompatible_fields:
        return (), comparison
    offset = 0.0 if comparison.reference_alignment is None else comparison.reference_alignment.offset_blank_to_sample_v
    aligned = []
    for target in sample.curves:
        for baseline in blank.curves:
            if baseline.direction is not target.direction:
                continue
            candidate = _difference(target, baseline, offset, config)
            if candidate is not None:
                aligned.append(candidate)
    if {item.curve.direction for item in aligned} != {Direction.ANODIC, Direction.CATHODIC}:
        flag = QCFlag("BLANK_COMMON_RANGE_INSUFFICIENT", "Both sweep directions require supported common potential intervals")
        comparison = replace(comparison, eligible=False, qc_flags=(*comparison.qc_flags, flag))
    return tuple(aligned), comparison


def check_difference_artifacts(
    aligned: tuple[DifferentialCurve, ...], blank_peaks: tuple[PeakCandidate, ...], comparison: BlankComparison,
    config: FcConfig,
) -> BlankComparison:
    flags = list(comparison.qc_flags)
    artifact_shift_signs = {}
    drift_offset = 0.0 if comparison.reference_alignment is None else comparison.reference_alignment.offset_blank_to_sample_v
    for item in aligned:
        curve = item.curve
        x, current = curve.potential_v, curve.current_ma
        if current.size < 3:
            continue
        # Second differences suppress smooth redox features in a noise estimate.
        noise = mad_sigma(np.diff(current, n=2)) / np.sqrt(6.0)
        threshold = max(config.minimum_peak_prominence_ma, config.minimum_peak_snr * noise)
        positive = detect_peaks(x, current, minimum_prominence=threshold, minimum_width_v=config.minimum_peak_width_v)
        negative = detect_peaks(x, current, sign=-1, minimum_prominence=threshold, minimum_width_v=config.minimum_peak_width_v)
        quiet = np.ones(x.size, dtype=bool)
        for peak in (*positive, *negative):
            quiet &= np.abs(x - peak.potential_v) > max(config.peak_match_tolerance_v, peak.width_v)
        if np.count_nonzero(quiet) >= config.blank_minimum_points:
            offset = float(np.median(current[quiet]))
            if abs(offset) > config.blank_background_shift_ma:
                flags.append(QCFlag("FC_MATRIX_INTERACTION_POSSIBLE", "Difference shows a broad current offset away from resolved peaks",
                                    value=offset, unit="mA"))
        known = [peak for peak in blank_peaks if peak.curve_id == item.blank_curve_id]
        for p in positive:
            for n in negative:
                separation = abs(p.potential_v - n.potential_v)
                if separation > config.blank_artifact_match_v:
                    continue
                small, big = min(p.prominence, n.prominence), max(p.prominence, n.prominence)
                center = (p.potential_v + n.potential_v) / 2
                if small < config.blank_artifact_balance_fraction * big:
                    continue
                for old in known:
                    if (abs(center - old.potential_v - drift_offset) <= config.peak_match_tolerance_v
                            and small >= config.blank_artifact_excursion_fraction * old.prominence_ma):
                        flags.append(QCFlag("DIFFERENTIAL_ARTIFACT", "Opposite-sign difference lobes surround a pre-existing blank peak",
                                            column=curve.direction.value, value=center, unit="V"))
                        shift_sign = np.sign(p.potential_v - n.potential_v) * curve.direction.sign
                        artifact_shift_signs.setdefault(curve.direction, set()).add(shift_sign)
                        break
    anodic = artifact_shift_signs.get(Direction.ANODIC, set())
    cathodic = artifact_shift_signs.get(Direction.CATHODIC, set())
    if anodic & cathodic:
        flags.append(QCFlag("REFERENCE_DRIFT", "Blank-peak displacements are consistent across both branches; independent verification required"))
    if artifact_shift_signs:
        flags.append(QCFlag("FC_MATRIX_INTERACTION_POSSIBLE", "The addition changes or shifts one or more existing voltammetric responses"))
    blocked = {"DIFFERENTIAL_ARTIFACT", "FC_MATRIX_INTERACTION_POSSIBLE", "REFERENCE_DRIFT"}
    return replace(comparison, eligible=comparison.eligible and not any(flag.code in blocked for flag in flags),
                   qc_flags=tuple(dict.fromkeys(flags)))
