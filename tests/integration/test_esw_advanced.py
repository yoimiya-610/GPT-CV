from dataclasses import replace
import json
from math import erf, pi, sqrt

import numpy as np
import pytest
from openpyxl import Workbook

from electrochem.core import ImportConfig, LSVInput, TraceData, TraceMetadata, read_trace, to_json
from electrochem.esw import ESWConfig, ESWStatus, QualityGrade, ReactionClass, analyze_esw, analyze_esw_window


def gaussian(x, amplitude=0.8, center=0.40, sigma=0.04):
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def input_data(x, y, *, sign=1, metadata=None, rate=True, time=True, raw=None, name="s1", mode="density"):
    metadata = metadata or TraceMetadata(
        reference_electrode="Li/Li+", reference_scale_id="ref-01", electrode_material="Pt",
        electrode_area_cm2=1.0, temperature_k=298.15, scan_rate_v_s=0.05 if rate else None,
        sample_state="fresh matched aliquots", r_u_ohm=0.0, ir_compensation_status="none",
    )
    return LSVInput(
        sample_id=name, formulation_id="f1", direction="anodic" if sign == 1 else "cathodic",
        trace=TraceData.from_measurements(
            potential_v=3 + sign * x if raw is None else raw,
            **({"current_density_ma_cm2": y} if mode == "density" else {"current_ma": y}),
            time_s=x / .05 if time else None, metadata=metadata,
        ),
    )


def codes(result):
    return {flag.code for flag in result.qc_flags}


@pytest.mark.parametrize("sign", [1, -1])
def test_unresolved_shoulder_requires_review_but_clean_wall_does_not(sign):
    x = np.linspace(0, 1.3, 1301)
    wall = 9 * np.maximum(x - .69, 0)
    shoulder = wall + gaussian(x, .22, .7967, .019)
    assert np.all(np.diff(shoulder[x > .70]) > 0)
    result = analyze_esw(input_data(x, sign * shoulder, sign=sign))
    event, = result.reaction_events
    assert event.reaction_class is ReactionClass.OVERLAPPED and not event.peaks
    assert event.charge is not None and event.charge.partial
    assert result.diagnostics.overlap.shoulder_potentials_v == pytest.approx((3 + sign * .7967,), abs=.003)
    assert result.quality_grade is QualityGrade.REVIEW
    assert "PEAK_WALL_SHOULDER" in codes(result)

    clean = analyze_esw(input_data(x, sign * wall, sign=sign))
    assert clean.diagnostics.overlap is None
    assert clean.quality_grade is QualityGrade.PASS


def test_periodic_terminal_ripple_is_not_an_isolated_peak_wall_shoulder():
    x = np.linspace(0, 1.3, 1301)
    ripple = np.minimum(7 * np.maximum(x - .71, 0), .85) * (1 + .12 * np.sin(143 * (x - .71)))
    result = analyze_esw(input_data(x, ripple))
    assert result.diagnostics.overlap is None
    assert result.quality_grade is QualityGrade.PASS
    assert result.reaction_events[0].reaction_class is ReactionClass.SUSTAINED_REACTION


def test_unsupported_early_excursion_cannot_be_skipped_for_a_first_boundary():
    x = np.linspace(0, 1.2, 1201)
    spike = gaussian(x, 1.2, .49, .0002)
    result = analyze_esw(input_data(x, spike + 4 * np.maximum(x - .60, 0)))
    assert result.first_onset_potential_v is None
    assert result.diagnostics.candidate_first_onset_v == pytest.approx(3.625, abs=.002)
    assert result.onset_potential_v == pytest.approx(3.625, abs=.002)
    assert "UNSUPPORTED_THRESHOLD_EXCURSION" in codes(result)


def test_filter_ringing_is_distinguished_from_a_measured_unsupported_excursion():
    x = np.linspace(0, 1.2, 601)
    response = 4 * np.maximum(x - .60, 0)
    response[0] = -2.6
    data = input_data(x, -response, sign=-1)
    config = ESWConfig()
    config = replace(config, common=replace(config.common, signal=replace(config.common.signal, sg_polyorder=2)))
    result = analyze_esw(data, config)
    assert "FILTER_ONLY_THRESHOLD_EXCURSION" in codes(result)
    assert "UNSUPPORTED_THRESHOLD_EXCURSION" not in codes(result)
    assert result.first_onset_potential_v == pytest.approx(2.375, abs=.003)
    assert result.onset_potential_v == pytest.approx(2.375, abs=.003)


@pytest.mark.parametrize("sign", [1, -1])
def test_auxiliary_estimates_remain_distinct_from_primary_threshold(sign):
    x = np.linspace(0, 1.2, 1201)
    baseline = .02 + .2 * x
    result = analyze_esw(input_data(x, baseline + sign * 4 * np.maximum(0, x - .60), sign=sign))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.quality_grade is QualityGrade.PASS
    assert result.onset_potential_v == pytest.approx(3 + sign * .625, abs=.002)
    assert result.tangent_onset_v == pytest.approx(3 + sign * .60, abs=.002)
    assert result.derivative_onset_v == pytest.approx(3 + sign * .60, abs=.004)
    evidence = result.diagnostics.tangent
    assert evidence.valid and evidence.reaction.r_squared > .999
    assert evidence.extrapolation_v > 0
    assert evidence.background.slope_per_v == pytest.approx(sign * .20, abs=1e-8)
    assert evidence.reaction.slope_per_v == pytest.approx(4.0 + sign * .20, abs=.01)
    assert result.exponential_growth_score == 0
    assert "LINEAR_CURRENT_FITS_AS_WELL" in result.diagnostics.exponential.rejection_reasons
    assert result.score_breakdown.score_kind == "boundary"
    assert sum(component.weight for component in result.score_breakdown.components) == pytest.approx(1)


def test_exponential_support_and_plateau_without_fit():
    x = np.linspace(0, 1.2, 1201)
    growing = .020 * np.maximum(0, np.expm1(7 * (x - .52)))
    result = analyze_esw(input_data(x, growing))
    evidence = result.diagnostics.exponential
    assert evidence.growth_score > .95
    assert evidence.log10_fit.slope_per_v > 0
    assert evidence.exponential_current_rmse < evidence.linear_current_rmse
    plateau = .25 * np.clip((x - .60) / .025, 0, 1)
    flat = analyze_esw(input_data(x, plateau))
    assert flat.status is ESWStatus.BOUNDARY_OBSERVED
    assert flat.exponential_growth_score == 0
    assert flat.tangent_onset_v is None
    assert "TANGENT_FIT_FAILED" in codes(flat)


@pytest.mark.parametrize("sign", [1, -1])
def test_local_peak_charge_uses_actual_time_with_direction_normalization(sign):
    x = np.linspace(0, 1.2, 1201)
    y = .02 + .2 * x + sign * gaussian(x)
    result = analyze_esw(input_data(x, y, sign=sign))
    event, = result.reaction_events
    peak, = result.localized_reaction_peaks
    assert peak.source_index == 400
    assert peak.source_row == result.diagnostics.prepared.trace.source_rows[400]
    charge = event.charge
    assert event.reaction_class is ReactionClass.LOCAL_PEAK
    assert charge.basis == "time" and charge.unit == "mC/cm²"
    a, b = sorted(sign * (value - 3) for value in charge.interval_v)
    factor = .8 * .04 * sqrt(pi / 2)
    area = factor * (erf((b - .4) / (.04 * sqrt(2))) - erf((a - .4) / (.04 * sqrt(2))))
    assert charge.value == pytest.approx(area / .05, rel=2e-4)
    assert peak.charge_mc_cm2 == charge.value
    assert peak.charge_mc is None


def test_charge_rate_fallback_integrates_raw_potential_after_ir_correction():
    x = np.linspace(0, 1.2, 2401)
    g = gaussian(x)
    baseline_slope = .22
    y = .02 + baseline_slope * x + g
    k = .05  # area of 1 cm² and resistance of 50 ohm convert mA/cm² to V.
    raw = 3 + x + k * y
    metadata = TraceMetadata(
        electrode_area_cm2=1.0, scan_rate_v_s=.05, reference_electrode="Li/Li+",
        r_u_ohm=50.0, ir_compensation_status="none",
    )
    result = analyze_esw(input_data(x, y, metadata=metadata, time=False, raw=raw))
    charge = result.reaction_events[0].charge
    assert charge.basis == "raw_potential_scan_rate"
    a, b = sorted(potential - 3 for potential in charge.interval_v)
    area = .8 * .04 * sqrt(pi / 2) * (erf((b - .4) / (.04 * sqrt(2))) - erf((a - .4) / (.04 * sqrt(2))))
    expected = ((1 + k * baseline_slope) * area + .5 * k * (gaussian(b)**2 - gaussian(a)**2)) / .05
    assert charge.value == pytest.approx(expected, rel=3e-4)
    assert abs(charge.value - area / .05) > .01


def test_charge_without_time_and_rate_is_unavailable_and_total_mode_has_own_units():
    x = np.linspace(0, 1.2, 1201)
    no_time = analyze_esw(input_data(x, gaussian(x), rate=False, time=False))
    assert no_time.localized_reaction_peaks[0].charge_mc_cm2 is None
    assert "CHARGE_TIME_OR_SCAN_RATE_UNAVAILABLE" in codes(no_time)
    metadata = TraceMetadata(reference_electrode="Li/Li+", ir_compensation_status="full")
    total = analyze_esw(input_data(x, gaussian(x), mode="total", metadata=metadata))
    assert total.reaction_events[0].charge.unit == "mC"
    assert total.localized_reaction_peaks[0].charge_mc > 0
    assert total.localized_reaction_peaks[0].charge_mc_cm2 is None


def test_resolved_multiple_peaks_share_event_charge_without_deconvolution():
    x = np.linspace(0, 1.2, 1201)
    response = gaussian(x, .80, .37, .040) + gaussian(x, .75, .49, .040)
    result = analyze_esw(input_data(x, response))
    event, = result.reaction_events
    assert len(event.peaks) == 2
    assert event.charge is not None and not event.charge.partial
    assert all(peak.charge_mc_cm2 is None for peak in event.peaks)
    assert "CHARGE_EVENT_ONLY" in codes(result)


def test_composite_peak_wall_does_not_allocate_charge_and_severe_overlap_withholds_boundary():
    x = np.linspace(0, 1.2, 1201)
    response = .28 * np.clip((x - .54) / .29, 0, 1) + gaussian(x, .64, .59, .055)
    result = analyze_esw(input_data(x, response))
    assert result.status is ESWStatus.REVIEW
    assert result.first_onset_potential_v is not None
    assert result.onset_potential_v is None
    assert result.sustained_reaction_region is None
    assert result.diagnostics.reverse_sustained_region is not None
    assert result.quality_grade is QualityGrade.FAIL
    assert "PEAK_WALL_OVERLAP_SEVERE" in codes(result)
    overlap = result.diagnostics.overlap
    assert overlap.severe and overlap.sensitivity_v > .035
    assert overlap.candidate_interval_v[0] < overlap.candidate_interval_v[1]
    assert result.reaction_events[-1].charge.partial
    assert result.localized_reaction_peaks[0].charge_mc_cm2 is None
    assert "peak_wall_separation" in result.diagnostics.uncertainty.unresolved_sources


def test_uncertainty_reports_definitional_sensitivity_separately_and_ru_component():
    x = np.linspace(0, 1.2, 1201)
    current = .02 + .18 * x + 4 * np.maximum(0, x - .60)
    data = input_data(x, current)
    metadata = replace(data.trace.metadata, r_u_ohm=30, r_u_uncertainty_ohm=3,
                       ir_compensation_status="partial", ir_compensation_fraction=.5)
    data = replace(data, trace=replace(data.trace, metadata=metadata, potential_v=3 + x + .015 * current))
    result = analyze_esw(data)
    evidence = result.diagnostics.uncertainty
    assert result.onset_potential_v == pytest.approx(3.625, abs=.002)
    assert {item.method for item in evidence.variants} == {"baseline", "filter"}
    assert evidence.sample_bracket_v[0] <= result.onset_potential_v <= evidence.sample_bracket_v[1]
    assert evidence.threshold_definition_range_v[1] - evidence.threshold_definition_range_v[0] > .08
    assert result.uncertainty_v < .005
    assert evidence.ru_component_v == pytest.approx((.02 + .18 * .625 + .10) * .001 * 1.5, rel=.02)
    assert "independent_repeatability" in evidence.unresolved_sources


def test_cycle_matches_peak_and_quantifies_attenuation_on_common_interval():
    x = np.linspace(0, 1.2, 1201)
    early = input_data(x, gaussian(x, .8) + 3 * np.maximum(0, x - .82))
    late = input_data(x, gaussian(x, .32, center=.406) + 3 * np.maximum(0, x - .846))
    result = analyze_esw(replace(early, cycle2_data=late.trace))
    comparison = result.cycle_comparison
    matched, = comparison.peak_comparisons
    assert comparison.conditions.comparable
    assert comparison.sustained_boundary_shift_v == pytest.approx(.026, abs=.002)
    assert matched.peak_shift_v == pytest.approx(.006, abs=.002)
    assert matched.charge_attenuation_fraction == pytest.approx(.60, abs=.025)
    assert matched.cycle1_charge.interval_v == matched.cycle2_charge.interval_v
    assert matched.current_attenuation_fraction == pytest.approx(.60, abs=.01)
    assert matched.charge_attenuation_fraction == result.localized_reaction_peaks[0].cycle2_attenuation_fraction
    assert "REACTION_DEPLETION_POSSIBLE" in codes(result)


def test_cycle_disappearance_requires_a_measured_interval_and_cannot_be_assumed_from_mismatch():
    x = np.linspace(0, 1.2, 1201)
    early = input_data(x, gaussian(x, .8))
    late = input_data(x, np.zeros_like(x))
    result = analyze_esw(replace(early, cycle2_data=late.trace))
    comparison, = result.cycle_comparison.peak_comparisons
    assert comparison.cycle2_peak_index is None
    assert comparison.charge_attenuation_fraction == pytest.approx(1)
    assert comparison.cycle2_charge.value == pytest.approx(0)
    incompatible = replace(late.trace, metadata=replace(late.trace.metadata, scan_rate_v_s=.20))
    refused = analyze_esw(replace(early, cycle2_data=incompatible))
    assert not refused.cycle_comparison.conditions.comparable
    assert "CYCLE_CONDITIONS_MISMATCH" in codes(refused)
    assert refused.localized_reaction_peaks[0].cycle2_attenuation_fraction is None
    assert "REACTION_DEPLETION_POSSIBLE" not in codes(refused)


def test_window_reports_exact_observed_difference_or_strict_censor_limit():
    x = np.linspace(0, 1.2, 1201)
    ramp = 4 * np.maximum(0, x - .60)
    anode = input_data(x, ramp, name="a1")
    cathode = input_data(x, -ramp, sign=-1, name="c1")
    exact = analyze_esw_window(anode, cathode)
    assert exact.conditions.comparable
    assert exact.esw_sustained_v == pytest.approx(1.25, abs=.002)
    assert exact.esw_first_v == pytest.approx(1.25, abs=.002)
    quiet = input_data(x, np.zeros_like(x))
    bound = analyze_esw_window(quiet, cathode)
    assert bound.esw_sustained_v is None
    assert bound.sustained.lower_bound_v == pytest.approx(1.825, abs=.002)
    assert bound.first.lower_bound_v == pytest.approx(1.825, abs=.002)
    assert bound.sustained.lower_bound_inclusive is False
    assert bound.anodic.score_breakdown.score_kind == "censoring"
    assert bound.anodic.quality_grade is QualityGrade.PASS
    report = json.loads(to_json(bound))
    assert report["sustained"]["width_v"] is None


def test_window_distinguishes_first_peak_from_sustained_censor_and_rejects_unmatched_conditions():
    x = np.linspace(0, 1.2, 1201)
    anode = input_data(x, gaussian(x))
    cathode = input_data(x, -4 * np.maximum(0, x - .60), sign=-1)
    result = analyze_esw_window(anode, cathode)
    assert result.esw_first_v is not None
    assert result.sustained.lower_bound_v is not None
    other = replace(cathode, trace=replace(cathode.trace, metadata=replace(
        cathode.trace.metadata, reference_electrode="LTO", sample_state=None,
    )))
    incompatible = analyze_esw_window(anode, other)
    assert not incompatible.conditions.comparable
    assert incompatible.conditions.mismatches == ("reference_electrode",)
    assert incompatible.conditions.missing_required == ("sample_state",)
    assert {"WINDOW_CONDITIONS_MISMATCH", "WINDOW_CONDITIONS_INCOMPLETE"} <= codes(incompatible)
    assert incompatible.esw_first_v is None and incompatible.sustained.lower_bound_v is None
    with pytest.raises(ValueError, match="anodic sweep"):
        analyze_esw_window(cathode, anode)


def test_window_keeps_unknown_sustained_limit_for_short_tail_and_no_boundary_order_assumption():
    xa = np.linspace(0, .67, 671)
    xc = np.linspace(0, 1.2, 1201)
    short = input_data(xa, 4 * np.maximum(0, xa - .61))
    cathode = input_data(xc, -4 * np.maximum(0, xc - .60), sign=-1)
    incomplete = analyze_esw_window(short, cathode)
    assert incomplete.anodic.status is ESWStatus.INSUFFICIENT_TAIL
    assert incomplete.first.width_v is not None
    assert incomplete.sustained.width_v is incomplete.sustained.lower_bound_v is None
    shifted = replace(cathode, trace=replace(cathode.trace, potential_v=cathode.trace.potential_v + 1.5))
    inverted = analyze_esw_window(input_data(xc, 4 * np.maximum(0, xc - .60)), shifted)
    assert inverted.conditions.comparable
    assert {"WINDOW_FIRST_BOUNDARIES_INVERTED", "WINDOW_SUSTAINED_BOUNDARIES_INVERTED"} <= codes(inverted)
    assert inverted.first.width_v is inverted.sustained.width_v is None


def test_quality_caps_unknown_ir_and_configurable_component_weights():
    x = np.linspace(0, 1.2, 1201)
    data = input_data(x, 4 * np.maximum(0, x - .60))
    metadata = replace(data.trace.metadata, ir_compensation_status="unknown")
    result = analyze_esw(replace(data, trace=replace(data.trace, metadata=metadata)))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.quality_grade is QualityGrade.REVIEW
    assert "IR_COMPENSATION_UNKNOWN" in result.score_breakdown.cap_reasons
    assert ESWConfig(boundary_score_weights=(1.0, 0, 0, 0, 0, 0, 0)).boundary_score_weights[1] == 0
    with pytest.raises(ValueError, match="weights summing to one"):
        ESWConfig(boundary_score_weights=(1.0, 1.0, 0, 0, 0, 0, 0))


def test_empty_signal_does_not_gain_boundary_evidence_from_absent_overlap():
    x = np.linspace(0, 1.2, 1201)
    result = analyze_esw(input_data(x, np.full_like(x, np.nan)))
    assert result.status is ESWStatus.INVALID_DATA
    assert result.confidence_score == 0.0
    assert result.quality_grade is QualityGrade.FAIL


@pytest.mark.parametrize("sign", [1, -1])
def test_sustained_event_has_partial_acquisition_charge(sign):
    x = np.linspace(0, 1.2, 1201)
    result = analyze_esw(input_data(x, sign * 4 * np.maximum(x - .60, 0), sign=sign))
    event, = result.reaction_events
    assert not event.peaks and event.reaction_class is ReactionClass.SUSTAINED_REACTION
    assert event.charge.partial and event.charge.basis == "time"
    assert event.charge.unit == "mC/cm²"
    assert event.charge.interval_v == pytest.approx((3 + sign * .625, 3 + sign * 1.2))
    assert event.charge.value == pytest.approx(2 * (.60**2 - .025**2) / .05)


def test_window_quality_and_zero_width_do_not_promote_directional_evidence():
    x = np.linspace(0, 1.2, 1201)
    wall = 4 * np.maximum(x - .60, 0)
    anode, cathode = input_data(x, wall), input_data(x, -wall, sign=-1)
    touching = replace(cathode, trace=replace(cathode.trace, potential_v=cathode.trace.potential_v + 1.25))
    result = analyze_esw_window(anode, touching)
    assert result.anodic.onset_potential_v == pytest.approx(result.cathodic.onset_potential_v)
    assert result.first.width_v is result.sustained.width_v is None
    assert "WINDOW_SUSTAINED_BOUNDARIES_INVERTED" in codes(result)

    result = analyze_esw_window(anode, cathode, ESWConfig(boundary_score_weights=(0, 0, 0, 0, 0, 0, 1)))
    assert result.anodic.quality_grade is QualityGrade.FAIL
    assert result.anodic.first_onset_potential_v is not None
    assert result.first.width_v is None
    assert "WINDOW_FIRST_QUALITY_FAILED" in codes(result)

    low = input_data(x, .19 * np.maximum(x - .8, 0))
    config = ESWConfig(sensitivity_thresholds_ma_cm2=(.01,), censor_score_weights=(0, 0, 0, 1))
    result = analyze_esw_window(low, cathode, config)
    assert result.anodic.status is ESWStatus.CENSORED and result.anodic.quality_grade is QualityGrade.FAIL
    assert result.anodic.censored_limit_v is not None
    assert result.first.lower_bound_v is result.sustained.lower_bound_v is None
    assert "WINDOW_SUSTAINED_QUALITY_FAILED" in codes(result)


def test_workbook_tabs_have_distinct_directional_and_cycle_provenance(tmp_path):
    path = tmp_path / "measurements.xlsx"
    x = np.linspace(0, 1.2, 1201)
    wall = 4 * np.maximum(x - .6, 0)
    anodic = input_data(x, wall)
    cathodic = input_data(x, -wall, sign=-1)
    later = input_data(x, 4 * np.maximum(x - .63, 0))
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, sweep in (("anodic", anodic), ("cathodic", cathodic), ("later", later)):
        sheet = workbook.create_sheet(name)
        sheet.append(("E/V", "I/mA", "time/s"))
        for row in zip(sweep.trace.potential_v, sweep.trace.current_density_ma_cm2, sweep.trace.time_s):
            sheet.append(tuple(map(float, row)))  # area = 1 cm² in this fixture
    workbook.save(path)
    workbook.close()

    def load(name):
        return read_trace(path, ImportConfig(sheet_name=name), metadata=anodic.trace.metadata, synthetic=True)

    anode = replace(anodic, trace=load("anodic"))
    window = analyze_esw_window(anode, replace(cathodic, trace=load("cathodic")))
    assert window.conditions.comparable and window.sustained.width_v == pytest.approx(1.25)
    assert "WINDOW_SHARED_SCAN_HISTORY" not in codes(window)
    cycle = analyze_esw(replace(anode, cycle2_data=load("later"))).cycle_comparison
    assert cycle.conditions.comparable and cycle.sustained_boundary_shift_v == pytest.approx(.03)
    duplicate = analyze_esw(replace(anode, cycle2_data=load("anodic"))).cycle_comparison
    assert not duplicate.conditions.comparable and "same_recorded_scan" in duplicate.conditions.mismatches
