from dataclasses import replace
import json

import numpy as np
import pytest
from openpyxl import Workbook

from electrochem.core import CVInput, ImportConfig, ReferenceCalibration, SWVData, SourceInfo, TraceData, read_trace, to_json
from electrochem.fc import EvidenceState, FcStatus, ReferencedPotential, analyze_fc_peaks, convert_potential_to_fc
from test_fc_basic import codes, sample, trace, wave


def dose_trace(name, concentration, *, center=.012, interference=(), **kwargs):
    return trace(name, concentration, (wave(center=center, ipa=.16 * concentration), *interference), **kwargs)


def rate_trace(name, rate, primary, exponent=.5):
    metadata = replace(primary.trace.metadata, scan_rate_v_s=rate)
    return trace(name, 1, (wave(ipa=.16 * (rate / .05)**exponent),), metadata=metadata)


def swv_for(primary, *, peak=.012, metadata=None, extra=None):
    potential = np.linspace(-.3, .3, 301)
    current = .12 * np.exp(-.5 * ((potential - peak) / .027)**2)
    if extra is not None:
        current += .10 * np.exp(-.5 * ((potential - extra) / .010)**2)
    net = TraceData.from_measurements(
        potential_v=potential, current_ma=current, metadata=metadata or primary.trace.metadata,
        source=SourceInfo(synthetic=True),
    )
    return SWVData(net_current_trace=net, frequency_hz=25, amplitude_v=.025, step_v=.002,
                   formulation_id="A", fc_concentration_mm=1)


def test_three_concentrations_support_identity_without_a_blank_and_reject_larger_interference():
    contaminant = (wave(.205, separation=.075, ipa=.30, sigma=.028),)
    main = dose_trace("main", 1., interference=contaminant)
    low = dose_trace("low", .5, interference=contaminant)
    high = dose_trace("high", 1.5, interference=contaminant)
    result = analyze_fc_peaks(sample(main, concentration_series=(low, main, high)))
    assert result.status is FcStatus.PASS
    assert result.evidence_level == 2
    assert result.e_half_v == pytest.approx(.012, abs=.002)
    assert result.score_breakdown.identity.items[1].state is EvidenceState.NOT_PROVIDED
    assert result.score_breakdown.identity.coverage == pytest.approx(.50)
    profiles = result.diagnostics.cross_experiment.concentration_profiles
    assert len(profiles) == 2
    assert profiles[0].concentrations_mm == (.5, 1., 1.5)
    fitted = result.concentration_fit_results
    assert fitted.state is EvidenceState.SUPPORTED
    assert fitted.anodic.fixed_potential_fit.slope == pytest.approx(.16, rel=.02)
    assert fitted.cathodic.fixed_potential_fit.slope == pytest.approx(-.16, rel=.02)
    assert fitted.anodic.peak_fit.n_levels == 3
    assert any(pair.e_mid_candidate_v > .15 and pair.cross_validation.concentration.state is EvidenceState.CONTRADICTED
               for pair in result.all_candidates)


def test_two_doses_are_unusable_as_a_linearity_claim_and_can_fall_back_to_an_eligible_blank():
    main = dose_trace("main", 1.)
    high = dose_trace("high", 1.5)
    result = analyze_fc_peaks(sample(main, concentration_series=(high,)))
    assert result.status is FcStatus.IDENTITY_UNCERTAIN
    assert result.concentration_fit_results.state is EvidenceState.UNUSABLE
    assert result.e_half_v is None
    assert "INSUFFICIENT_CONCENTRATION_EVIDENCE" in codes(result)
    mismatched = replace(high, solvent_id="different solvent")
    qualified = analyze_fc_peaks(sample(main, trace("blank", 0), concentration_series=(mismatched,)))
    assert qualified.status is FcStatus.PASS
    assert qualified.evidence_level == 1
    assert qualified.concentration_fit_results.state is EvidenceState.UNUSABLE
    ignored = next(row for row in qualified.diagnostics.cross_experiment.admissions if row.trace_id == "high")
    assert not ignored.comparable and "solvent_id" in ignored.reasons


def test_displacement_lobes_do_not_turn_a_moving_interference_into_fc():
    main = trace("moving-mid", 1., (wave(center=.013, ipa=.30, sigma=.024),))
    low = trace("moving-low", .50, (wave(center=0., ipa=.30, sigma=.024),))
    high = trace("moving-high", 1.50, (wave(center=.026, ipa=.30, sigma=.024),))
    result = analyze_fc_peaks(sample(main, concentration_series=(low, high)))
    assert result.e_half_v is None
    assert result.diagnostics.cross_experiment.concentration_profiles
    assert result.concentration_fit_results.state is not EvidenceState.SUPPORTED
    assert "FC_MATRIX_INTERACTION_POSSIBLE" in codes(result)


def test_level_3_combines_measured_dose_rate_and_independent_repeat_evidence():
    primary = replace(dose_trace("r1", 1.), replicate_id="aliquot-1", reference_drift_bound_v=None)
    repeat = replace(dose_trace("r2", 1., center=.013), replicate_id="aliquot-2", reference_drift_bound_v=None)
    fast, slow = rate_trace("fast", .1, primary), rate_trace("slow", .02, primary)
    data = CVInput(
        sample_id="S1", formulation_id="A", traces=(primary, slow, repeat, fast),
        concentration_series=(dose_trace("low", .5), dose_trace("high", 1.5)), swv_data=swv_for(primary),
    )
    result = analyze_fc_peaks(data)
    assert result.status is FcStatus.PASS
    assert result.evidence_level == 3
    assert result.e_half_v == pytest.approx(.012, abs=.002)
    assert result.scan_rate_fit_results.state is EvidenceState.SUPPORTED
    assert result.scan_rate_exponent == pytest.approx(.5, abs=.03)
    assert result.randles_sevcik_r2 > .995
    assert result.scan_rate_fit_results.anodic.diffusion.loo_rmse < result.scan_rate_fit_results.anodic.surface.loo_rmse
    assert result.scan_rate_fit_results.anodic.preferred_model == "diffusion"
    assert result.swv_comparison.state is EvidenceState.SUPPORTED
    assert result.evidence_coverage.qualified_independent_repeats
    assert result.evidence_coverage.qualified_scan_rates
    assert result.diagnostics.uncertainty.independent_midpoint_range_v == pytest.approx(.001, abs=.0003)
    serialized = json.loads(to_json(result))
    assert serialized["concentration_fit_results"]["state"] == "SUPPORTED"
    assert len(serialized["scan_rate_fit_results"]["points"]) == 3


def test_swv_rejects_a_different_origin():
    primary = dose_trace("main", 1.)
    ideal = swv_for(primary)
    mixed_scope = replace(ideal, net_current_trace=replace(ideal.net_current_trace, source=SourceInfo(synthetic=False)))
    result = analyze_fc_peaks(sample(primary, trace("blank", 0), swv_data=mixed_scope))
    assert result.swv_comparison.state is EvidenceState.UNUSABLE
    assert "data_origin" in result.diagnostics.cross_experiment.swv.reasons


def test_two_rates_abstain_and_strong_surface_evidence_blocks_reference_only():
    main = dose_trace("main", 1.)
    blank = trace("blank", 0)
    fast, slow = rate_trace("fast", .1, main, exponent=1), rate_trace("slow", .02, main, exponent=1)
    two = CVInput(sample_id="S1", formulation_id="A", traces=(main, fast), blank_cv=blank)
    limited = analyze_fc_peaks(two)
    assert limited.status is FcStatus.PASS
    assert limited.scan_rate_fit_results.state is EvidenceState.UNUSABLE
    assert limited.randles_sevcik_r2 is None
    result = analyze_fc_peaks(replace(two, traces=(main, fast, slow)))
    assert result.status is FcStatus.FC_QUALITY_LOW
    assert result.identity_score >= .8
    assert result.e_half_v is None
    assert result.scan_rate_exponent == pytest.approx(1, abs=.04)
    assert result.scan_rate_fit_results.anodic.preferred_model == "surface"
    assert "FC_SURFACE_CONTROL_POSSIBLE" in codes(result)


def test_trace_reuse_cannot_supply_an_independent_repeat():
    real = replace(dose_trace("main", 1.), replicate_id="aliquot-1")
    duplicate = replace(real, trace_id="as-repeat", replicate_id="aliquot-2")
    result = analyze_fc_peaks(CVInput(sample_id="S1", formulation_id="A", traces=(real, duplicate), blank_cv=trace("blank", 0)))
    record = next(item for item in result.diagnostics.cross_experiment.admissions if item.trace_id == "as-repeat")
    assert "duplicate_acquisition_or_trace_id" in record.reasons
    assert result.top_candidates[0].cross_validation.independent_repeats.state is EvidenceState.UNUSABLE
    assert not result.evidence_coverage.qualified_independent_repeats


def test_swv_comparison_preserves_net_current_axis_and_optional_ambiguity():
    main = dose_trace("main", 1.)
    blank = trace("blank", 0)
    wrong_axis = replace(main.trace.metadata, r_u_ohm=75.)
    swv = swv_for(main, metadata=wrong_axis)
    withheld = analyze_fc_peaks(sample(main, blank, swv_data=swv))
    assert withheld.status is FcStatus.PASS
    assert withheld.swv_comparison.state is EvidenceState.UNUSABLE
    diagnostics = withheld.diagnostics.cross_experiment.swv
    assert "verified_axis_without_net_current_ir" in diagnostics.reasons
    assert diagnostics.peaks[0].potential_v == pytest.approx(.012, abs=.002)
    ambiguous = analyze_fc_peaks(sample(main, blank, swv_data=swv_for(main, peak=.007, extra=.047)))
    assert ambiguous.swv_comparison.state is EvidenceState.UNUSABLE
    assert len(ambiguous.diagnostics.cross_experiment.swv.peaks) == 2


@pytest.mark.parametrize(("overrides", "finding", "expected"), [
    ({"r_u_ohm": 100, "ir_compensation_status": "full", "instrument_compensation_ohm": 40},
     "IR_METADATA_CONFLICT", EvidenceState.UNUSABLE),
    ({"ir_compensation_fraction": .5}, "IR_METADATA_CONFLICT", EvidenceState.UNUSABLE),
    ({"r_u_ohm": 100, "ir_compensation_status": "full", "instrument_compensation_ohm": 130},
     "OVERCOMPENSATION_POSSIBLE", EvidenceState.UNUSABLE),
    ({"r_u_ohm": 100, "ir_compensation_status": "full", "instrument_compensation_ohm": 100},
     None, EvidenceState.SUPPORTED),
])
def test_swv_admission_validates_compensation_metadata(overrides, finding, expected):
    main = dose_trace("main", 1.)
    metadata = replace(main.trace.metadata, **overrides)
    swv = swv_for(main, metadata=metadata)
    result = analyze_fc_peaks(sample(main, trace("blank", 0), swv_data=swv))
    assert result.swv_comparison.state is expected
    diagnostics = result.diagnostics.cross_experiment.swv
    assert diagnostics.peaks[0].potential_v == pytest.approx(.012, abs=.002)
    assert finding in diagnostics.reasons if finding is not None else not diagnostics.reasons


def test_workbook_tabs_admit_distinct_blank_and_repeat_but_reject_same_tab_copy(tmp_path):
    path = tmp_path / "fc.xlsx"
    primary = replace(dose_trace("primary", 1.), replicate_id="aliquot-1")
    repeat = replace(dose_trace("repeat", 1., center=.013), replicate_id="aliquot-2")
    blank = trace("blank", 0)
    workbook = Workbook()
    workbook.remove(workbook.active)
    for item in (primary, repeat, blank):
        sheet = workbook.create_sheet(item.trace_id)
        sheet.append(("E/V", "programmed_potential_v", "I/A", "time/s"))
        raw = item.trace
        for row in zip(raw.potential_v, raw.programmed_potential_v, raw.current_a, raw.time_s):
            sheet.append(tuple(map(float, row)))
    workbook.save(path)
    workbook.close()

    def load(item):
        config = ImportConfig(sheet_name=item.trace_id)
        return replace(item, trace=read_trace(path, config, metadata=item.trace.metadata, synthetic=True))

    primary, repeat, blank = map(load, (primary, repeat, blank))
    copy = replace(load(primary), trace_id="copy", replicate_id="aliquot-3")
    result = analyze_fc_peaks(CVInput(sample_id="S1", formulation_id="A", traces=(primary, repeat, copy), blank_cv=blank))
    assert result.status is FcStatus.PASS and result.e_half_v == pytest.approx(.012, abs=.002)
    admissions = {entry.trace_id: entry for entry in result.diagnostics.cross_experiment.admissions}
    assert admissions["repeat"].comparable and admissions["blank"].comparable
    assert "duplicate_acquisition_or_trace_id" in admissions["copy"].reasons
    false_blank = replace(load(primary), trace_id="false-blank", fc_concentration_mm=0)
    rejected = analyze_fc_peaks(sample(primary, false_blank))
    assert rejected.e_half_v is None and "BLANK_MISMATCH" in codes(rejected)


def test_calibrated_lto_conversion_preserves_voltage_scale_and_uncertainty_components():
    meta = replace(trace("config", 0).trace.metadata, reference_electrode="LTO", reference_scale_id="lto-01")
    main = dose_trace("main", 1., metadata=meta)
    blank = trace("blank", 0, metadata=meta)
    calibrated = ReferenceCalibration(reference_electrode="LTO", potential_vs_li_v=1.55, uncertainty_v=.003,
                                      basis="paired lithium reference in the same matrix")
    result = analyze_fc_peaks(sample(main, blank, reference_calibration=calibrated))
    assert result.status is FcStatus.PASS
    assert result.e_li_vs_fc_v == pytest.approx(-1.562, abs=.002)
    original = ReferencedPotential(values_v=np.array([3., 4.]), reference_electrode="Li/Li+", uncertainty_v=.002)
    converted = convert_potential_to_fc(original, result)
    np.testing.assert_allclose(converted.values_v, [1.438, 2.438], atol=.002)
    assert converted.reference_electrode == "Fc/Fc+"
    assert converted.uncertainty_v == .002
    assert converted.calibration_uncertainty_v == .003
    assert converted.midpoint_numerical_sensitivity_v == result.uncertainty_v
    same_scale = ReferencedPotential(values_v=.30, reference_electrode="LTO", reference_scale_id="lto-01")
    local = convert_potential_to_fc(same_scale, result)
    assert local.values_v == pytest.approx(.288, abs=.002)
    with pytest.raises(ValueError, match="identifiers"):
        convert_potential_to_fc(replace(same_scale, reference_scale_id="unmatched"), result)
    without = analyze_fc_peaks(sample(main, blank))
    assert without.status is FcStatus.PASS and without.e_li_vs_fc_v is None
    with pytest.raises(ValueError, match="RE-to-Li"):
        convert_potential_to_fc(original, without)
    candidate = analyze_fc_peaks(sample(main))
    with pytest.raises(ValueError, match="qualified Fc"):
        convert_potential_to_fc(same_scale, candidate)


def test_shared_ru_uncertainty_uses_the_signed_peak_current_sum():
    meta = replace(trace("config", 0).trace.metadata, r_u_ohm=120, r_u_uncertainty_ohm=4.0,
                   ir_compensation_status="partial", ir_compensation_fraction=.5)
    main = trace("main", 1., (wave(ipa=.15, ipc=.12),), metadata=meta)
    result = analyze_fc_peaks(sample(main))
    pair = result.top_candidates[0]
    total = pair.anodic.measured_current_ma + pair.cathodic.measured_current_ma
    observed = result.diagnostics.uncertainty
    assert observed.shared_ru_component_v == pytest.approx(abs(total) * 4.0 * .5 / 2000)
    assert observed.filter_midpoint_sensitivity_v is not None
    assert "anodic_cathodic_error_covariance" in observed.unresolved_sources
    assert "experimental_repeatability" in observed.unresolved_sources
