from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from electrochem.core import LSVInput, SourceInfo, TraceData, TraceMetadata, to_json
from electrochem.esw import CurrentMode, ESWConfig, ESWStatus, QualityGrade, ReactionClass, analyze_esw, load_esw_config


def lsv(x, reaction, *, sign=1, density=True, ocp=None, baseline=None, metadata=None, origin=3.0):
    if baseline is None:
        baseline = .025 + .17 * x
    current = baseline + sign * reaction
    channel = {"current_density_ma_cm2": current} if density else {"current_ma": current}
    trace = TraceData.from_measurements(
        potential_v=origin + sign * x, time_s=x / .05, source=SourceInfo(synthetic=True),
        metadata=metadata or TraceMetadata(reference_electrode="Li/Li+", r_u_ohm=0, ir_compensation_status="none"),
        **channel,
    )
    return LSVInput(sample_id="S1", formulation_id="F1", trace=trace,
                    direction="anodic" if sign > 0 else "cathodic", ocp_v=ocp)


def codes(result):
    return {flag.code for flag in result.qc_flags}


def gaussian(x, center, width, amplitude):
    return amplitude * np.exp(-.5 * ((x - center) / width) ** 2)


def test_esw_config_file_matches_defaults():
    path = Path(__file__).resolve().parents[2] / "configs" / "esw.yaml"
    assert load_esw_config(path) == ESWConfig()


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("irregular", [False, True])
def test_clean_sweep_recovers_analytical_threshold_boundary(sign, irregular):
    x = np.linspace(0, 1.2, 1201)
    if irregular:
        x += .0003 * np.sin(np.arange(x.size))
    response = 4 * np.maximum(0, x - .60)
    result = analyze_esw(lsv(x, response, sign=sign))
    true_e = 3.0 + sign * (.60 + .10 / 4)
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.first_onset_potential_v == pytest.approx(true_e, abs=.002)
    assert result.onset_potential_v == pytest.approx(true_e, abs=.002)
    assert result.sustained_reaction_region.above_threshold_fraction == pytest.approx(1)
    assert result.diagnostics.forward_sustained_onset_v == pytest.approx(true_e, abs=.002)
    assert result.reaction_events[-1].charge.value is not None
    assert result.reaction_events[-1].charge.unit == "mC/cm²"
    assert result.censored_limit_v is None
    assert result.diagnostics.segments[0].normalized_first_derivative[-30] == pytest.approx(4, abs=.01)


@pytest.mark.parametrize(("sign", "relation"), [(1, ">"), (-1, "<")])
def test_no_effect_or_wrong_polarity_is_directionally_censored(sign, relation):
    x = np.linspace(0, 1, 1001)
    result = analyze_esw(lsv(x, -4 * np.maximum(0, x - .55), sign=sign))
    assert result.status is ESWStatus.CENSORED
    assert (result.first_onset_potential_v, result.onset_potential_v) == (None, None)
    assert result.censored_limit_v == 3 + sign
    assert result.censoring_direction == "right"
    assert result.censoring_relation == relation
    assert "CENSORED_NO_SUSTAINED_ONSET" in codes(result)


def test_two_recovered_peaks_and_a_later_plateau_are_independent_events():
    x = np.linspace(0, 1.3, 1301)
    response = gaussian(x, .34, .026, .7) + gaussian(x, .61, .03, .55)
    response += .25 * np.clip((x - .90) / .04, 0, 1)
    result = analyze_esw(lsv(x, response, sign=-1))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.first_onset_potential_v > result.onset_potential_v
    assert result.onset_potential_v == pytest.approx(3 - .916, abs=.003)
    assert [event.reaction_class for event in result.reaction_events] == [
        ReactionClass.LOCAL_PEAK, ReactionClass.LOCAL_PEAK, ReactionClass.SUSTAINED_REACTION,
    ]
    assert len(result.localized_reaction_peaks) == 2
    for peak, expected in zip(result.localized_reaction_peaks, (3 - .34, 3 - .61)):
        assert peak.e_peak_v == pytest.approx(expected, abs=.002)
        assert peak.corrected_peak_height_ma_cm2 < 0
        assert peak.j_peak_ma_cm2 < 0
        assert peak.recovery_fraction > .98


def test_local_peak_alone_preserves_first_but_censors_sustained():
    x = np.linspace(0, 1, 1001)
    result = analyze_esw(lsv(x, gaussian(x, .42, .035, 1.1)))
    assert result.status is ESWStatus.CENSORED
    assert result.first_onset_potential_v < 3.42
    assert result.onset_potential_v is None
    assert result.censored_limit_v == 4
    assert "CENSORED_NO_SUSTAINED_ONSET" in codes(result)
    assert result.localized_reaction_peaks[0].reaction_class is ReactionClass.LOCAL_PEAK


def test_short_subthreshold_notch_keeps_sustained_plateau():
    x = np.linspace(0, 1.2, 2401)
    plateau = .22 * np.clip((x - .48) / .045, 0, 1)
    response = plateau - gaussian(x, .9, .004, .22)
    result = analyze_esw(lsv(x, response))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.onset_potential_v == pytest.approx(3.50045, abs=.003)
    region = result.sustained_reaction_region
    assert .0 < region.max_subthreshold_gap_v < .010
    assert region.above_threshold_fraction >= .95
    assert region.positive_slope_fraction < .85
    assert not region.positive_slope_reference_met
    assert "SUSTAINED_SHORT_GAP" in codes(result)
    assert "FORWARD_SPLIT_BY_TOLERATED_GAP" in codes(result)
    assert "PEAK_WALL_OVERLAP" not in codes(result)


def test_terminal_single_sample_spike_cannot_fabricate_any_boundary():
    x = np.linspace(0, 1, 1001)
    response = np.zeros_like(x)
    response[-1] = 2.0
    result = analyze_esw(lsv(x, response))
    assert result.status is ESWStatus.REVIEW
    assert result.censored_limit_v is None
    assert not result.first_reaction_censored
    assert result.first_onset_potential_v is None
    assert result.onset_potential_v is None
    assert "UNSUPPORTED_THRESHOLD_EXCURSION" in codes(result)
    assert not result.reaction_events


def test_early_current_decay_with_residual_is_passivation_like():
    x = np.linspace(0, 1.2, 1201)
    response = np.interp(x, [0, .30, .40, .58, .97, 1.2], [0, 0, .8, .24, .055, .055])
    result = analyze_esw(lsv(x, response))
    assert result.status is ESWStatus.PASSIVATION_LIKE
    assert result.first_onset_potential_v == pytest.approx(3.3125, abs=.004)
    assert result.onset_potential_v is None
    assert result.censored_limit_v is None
    assert "PASSIVATION_LIKE_RESPONSE" in codes(result)


def test_truncated_growth_preserves_first_event_without_sustained_boundary():
    x = np.linspace(0, .67, 671)
    result = analyze_esw(lsv(x, 4 * np.maximum(0, x - .61)))
    assert result.status is ESWStatus.INSUFFICIENT_TAIL
    assert result.first_onset_potential_v == pytest.approx(3.635, abs=.003)
    assert result.onset_potential_v is None
    assert result.censored_limit_v is None
    assert {"INSUFFICIENT_TAIL", "TRUNCATED_EVENT"} <= codes(result)


def test_falling_flank_at_endpoint_leaves_candidate_for_review():
    x = np.linspace(0, .827, 828)
    result = analyze_esw(lsv(x, gaussian(x, .80, .030, .95)))
    assert result.status is ESWStatus.INSUFFICIENT_TAIL
    assert result.diagnostics.reverse_sustained_region is not None
    assert result.sustained_reaction_region is None
    assert result.onset_potential_v is None
    assert result.localized_reaction_peaks[0].reaction_class is ReactionClass.TRUNCATED_EVENT


def test_noisy_slope_uses_raw_residual_mad_and_reports_actual_sensitivity_thresholds():
    x = np.linspace(0, 1.2, 1201)
    random = np.random.default_rng(524333)
    y = .04 + .22 * x + random.normal(0, .027, size=x.size)
    input_data = lsv(x, 5 * np.maximum(0, x - .62), baseline=y)
    result = analyze_esw(input_data)
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert result.noise_sigma_ma_cm2 == pytest.approx(.027, abs=.005)
    threshold = result.threshold_used_ma_cm2
    assert threshold == pytest.approx(6 * result.noise_sigma_ma_cm2)
    assert result.onset_potential_v == pytest.approx(3.62 + threshold / 5, abs=.020)
    low, middle, *_, high = result.diagnostics.sensitivity
    assert low.effective_threshold == middle.effective_threshold == threshold
    assert high.effective_threshold == .5
    assert high.onset_potential_v > low.onset_potential_v


def test_irregular_or_unsupported_gap_is_never_treated_as_complete_censoring():
    x = np.r_[np.linspace(0, .45, 451), np.linspace(.6, 1, 401)]
    result = analyze_esw(lsv(x, np.zeros_like(x)))
    assert result.status is ESWStatus.REVIEW
    assert not result.diagnostics.complete_observation
    assert result.censored_limit_v is None
    assert "ESW_OBSERVATION_INCOMPLETE" in codes(result)


def test_total_current_mode_and_raw_threshold_are_separate():
    x = np.linspace(0, 1, 1001)
    response = 2 * np.maximum(0, x - .50)
    config = ESWConfig(absolute_threshold_ma=.16, raw_threshold_ma=.16)
    result = analyze_esw(lsv(x, response, density=False, baseline=.065 + .025 * x), config)
    assert result.current_mode is CurrentMode.TOTAL
    assert result.threshold_used_ma == .16
    assert result.threshold_used_ma_cm2 is None
    assert result.onset_potential_v == pytest.approx(3.58, abs=.003)
    raw = result.diagnostics.raw_threshold_result
    assert raw.definition == "uncorrected_current"
    assert raw.onset_potential_v < result.onset_potential_v
    output = json.loads(to_json(result))
    assert output["current_mode"] == "mA"
    assert output["diagnostics"]["prepared"]["trace"]["source"]["synthetic"] is True


def test_short_scan_with_insufficient_baseline_does_not_manufacture_bound():
    x = np.linspace(0, .060, 61)
    result = analyze_esw(lsv(x, np.zeros_like(x)))
    assert result.status is ESWStatus.REVIEW
    assert result.onset_potential_v is None
    assert result.censored_limit_v is None
    assert "BASELINE_UNRELIABLE" in codes(result)


def test_ocp_peak_is_rejected_as_background_and_remains_detectable():
    x = np.linspace(0, 1, 1001)
    response = gaussian(x, .30, .028, .95)
    result = analyze_esw(lsv(x, response, ocp=3.3))
    assert result.status is ESWStatus.CENSORED
    assert result.diagnostics.selected_baseline.basis == "initial"
    assert any(not fit.accepted and fit.basis == "ocp" for fit in result.diagnostics.baseline_candidates)
    assert result.localized_reaction_peaks[0].e_peak_v == 3.3


def test_reaction_active_at_scan_start_leaves_first_onset_unobserved():
    x = np.linspace(0, 1.2, 1201)
    response = np.interp(x, [0, .035, .080, .145, .195, 1.2], [.6, 1.0, .3, .7, 0., 0.])
    config = ESWConfig(baseline_window_fractions=(1.0,))
    result = analyze_esw(lsv(x, response, ocp=3.49), config)
    assert result.diagnostics.selected_baseline.basis == "ocp"
    assert result.status is ESWStatus.ALREADY_REACTIVE
    assert result.first_onset_potential_v is None
    assert result.censored_limit_v is None
    assert "START_ABOVE_THRESHOLD" in codes(result)


def test_partial_ir_correction_reports_boundary_in_corrected_potential():
    x = np.linspace(0, 1.2, 1201)
    reaction = 4 * np.maximum(0, x - .60)
    metadata = TraceMetadata(reference_electrode="Li/Li+", electrode_area_cm2=.25,
                             r_u_ohm=200, ir_compensation_status="partial", ir_compensation_fraction=.5)
    base = lsv(x, reaction, metadata=metadata)
    exported = base.trace.potential_v + base.trace.current_density_ma_cm2 * (.25 / 1000) * 100
    analysis = analyze_esw(replace(base, trace=replace(base.trace, potential_v=exported)))
    assert analysis.diagnostics.axis_basis == "ir_corrected"
    assert analysis.onset_potential_v == pytest.approx(3.625, abs=.003)
    np.testing.assert_allclose(analysis.diagnostics.prepared.ir.potential_corr_v, base.trace.potential_v)


def test_exact_terminal_record_duplicate_does_not_look_like_a_dropped_tail():
    x = np.r_[np.linspace(0, 1.1, 1101), 1.1]
    result = analyze_esw(lsv(x, 3 * np.maximum(0, x - .58)))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert "DUPLICATE_SAMPLE" in codes(result)
    assert result.diagnostics.complete_observation


def test_sustained_wall_overlap_retains_candidate_and_peak_information():
    x = np.linspace(0, 1.2, 1201)
    response = .22 * np.clip((x - .45) / .06, 0, 1) + gaussian(x, .65, .045, .5)
    result = analyze_esw(lsv(x, response))
    assert result.status is ESWStatus.BOUNDARY_OBSERVED
    assert "PEAK_WALL_OVERLAP" in codes(result)
    assert result.localized_reaction_peaks[0].reaction_class is ReactionClass.OVERLAPPED
    assert result.localized_reaction_peaks[0].e_peak_v == pytest.approx(3.65, abs=.002)


def test_monotonic_growth_shoulder_is_not_released_as_a_clean_boundary():
    x = np.linspace(0, 1.3, 1301)
    potential = .8 + x
    response = 9 * np.maximum(x - .69, 0) + gaussian(x, .7967, .019, .22)
    current = .37 * (.008 + .055 * x + response)
    metadata = TraceMetadata(reference_electrode="Li/Li+", electrode_material="Pt", electrode_area_cm2=.37,
                             scan_rate_v_s=.1, r_u_ohm=0, ir_compensation_status="none")
    trace = TraceData.from_measurements(potential_v=potential, current_ma=current, time_s=x / .1, metadata=metadata)
    result = analyze_esw(LSVInput(sample_id="shoulder", formulation_id="synthetic", trace=trace,
                                  direction="anodic"))
    assert result.diagnostics.overlap is not None
    assert result.diagnostics.overlap.shoulder_potentials_v
    assert result.quality_grade is QualityGrade.REVIEW
    assert "PEAK_WALL_OVERLAP" in codes(result)
    assert result.onset_potential_v is not None


def test_ohmic_axis_distortion_keeps_candidate_without_publishable_boundary():
    x = np.linspace(0, 1, 1001)
    metadata = TraceMetadata(reference_electrode="Li/Li+", electrode_area_cm2=2, r_u_ohm=200,
                             ir_compensation_status="none")
    response = 4 * np.maximum(0, x - .55)
    result = analyze_esw(lsv(x, response, metadata=metadata))
    assert result.status is ESWStatus.REVIEW
    assert "IR_AXIS_DISTORTED" in codes(result)
    assert result.first_onset_potential_v is None
    assert result.onset_potential_v is None
    assert result.diagnostics.candidate_first_onset_v == pytest.approx(3.575, abs=.003)
    assert result.diagnostics.axis_basis == "exported"


def test_separate_forward_reverse_evidence_can_trigger_review():
    x = np.linspace(0, 1.2, 2401)
    response = np.interp(x, [0., .43, .48, .65, .67, .86, .88, 1.2],
                         [0., 0., .22, .22, .08, .08, .22, .22])
    common = ESWConfig().common
    config = ESWConfig(common=replace(common, signal=replace(common.signal, sg_window_v=.008)))
    result = analyze_esw(lsv(x, response), config)
    assert result.status is ESWStatus.REVIEW
    assert "FORWARD_REVERSE_DISAGREEMENT" in codes(result)
    assert result.onset_potential_v is None
    assert result.diagnostics.reverse_sustained_region.start_v == pytest.approx(3.86286, abs=.003)
