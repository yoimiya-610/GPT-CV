from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from electrochem.core import BlankReferenceAlignment, CVInput, CVTrace, Direction, SourceInfo, TraceData, TraceMetadata, to_json
from electrochem.fc import EvidenceState, FcConfig, FcStatus, analyze_fc_peaks, load_fc_config


def wave(center=.012, separation=.060, ipa=.16, ipc=None, sigma=.045):
    return center, separation, ipa, ipa if ipc is None else ipc, sigma


def trace(
    trace_id, dose, waves=(), *, step=.001, bounds=(-.38, .38), cycles=1, reference_shift=0.,
    metadata=None, switch_decay=None, time=True, drift_bound=.001, noise=0.0, per_cycle=None, baseline_slope=.04,
):
    lower, upper = bounds
    forward = np.linspace(lower, upper, round((upper - lower) / step) + 1)
    potential = np.r_[forward, forward[-2::-1]]
    direction = np.r_[np.ones(forward.size), -np.ones(forward.size - 1)]
    metadata = metadata or TraceMetadata(
        reference_electrode="Li/Li+", reference_scale_id="ref-01", electrode_material="Pt",
        electrode_area_cm2=.2, scan_rate_v_s=.05, temperature_k=298.15,
        sample_state="matched fresh aliquots", electrode_preparation="polished", r_u_ohm=0., ir_compensation_status="none",
    )
    scan_rate = metadata.scan_rate_v_s or .05
    elapsed = np.maximum(0., (upper - potential) / scan_rate)
    grids, signals = [], []
    rng = np.random.default_rng(98031)
    for cycle in range(cycles):
        active = waves if per_cycle is None else per_cycle[cycle]
        current = .02 + baseline_slope * potential
        if switch_decay is not None:
            current = current + np.where(direction == -1, switch_decay(elapsed), 0.)
        for center, separation, anodic, cathodic, sigma in active:
            amplitudes = np.where(direction > 0, anodic, cathodic)
            current += direction * amplitudes * np.exp(-.5 * ((potential - center - direction * separation / 2) / sigma) ** 2)
        if noise:
            current += rng.normal(0, noise, current.shape)
        start = 1 if cycle > 0 else 0
        grids.append(potential[start:])
        signals.append(current[start:])
    interface = np.concatenate(grids)
    measured = np.concatenate(signals)
    resistance = metadata.r_u_ohm or 0
    fraction = metadata.ir_compensation_fraction or 0
    raw = interface + reference_shift + resistance * (1 - fraction) * measured / 1000
    return CVTrace(
        trace_id=trace_id, fc_concentration_mm=dose, solvent_id="EC-DMC", dilution_fraction=.005,
        reference_drift_bound_v=drift_bound,
        trace=TraceData.from_measurements(
            potential_v=raw, programmed_potential_v=interface, current_ma=measured,
            time_s=np.arange(interface.size) * (forward[1] - forward[0]) / scan_rate if time else None,
            metadata=metadata, source=SourceInfo(synthetic=True),
        ),
    )


def sample(spiked, blank=None, **kwargs):
    return CVInput(sample_id="S1", formulation_id="A", traces=(spiked,), blank_cv=blank, **kwargs)


def codes(result):
    return {flag.code for flag in result.qc_flags}


def test_fc_yaml_file_matches_defaults():
    path = Path(__file__).resolve().parents[2] / "configs" / "fc.yaml"
    assert load_fc_config(path) == FcConfig()


def test_single_cv_returns_continuous_candidate_but_no_chemical_identity():
    center = .01231
    result = analyze_fc_peaks(sample(trace("sample", 1, (wave(center=center),))))
    assert result.status is FcStatus.IDENTITY_UNCERTAIN
    assert result.evidence_level == 0
    assert result.e_half_v is None
    assert result.e_mid_candidate_v == pytest.approx(center, abs=.001)
    assert result.e_pa_corr_v == pytest.approx(center + .030, abs=.001)
    assert result.e_pc_corr_v == pytest.approx(center - .030, abs=.001)
    assert result.delta_ep_corr_v == pytest.approx(.060, abs=.002)
    assert result.ipc_ipa_ratio == pytest.approx(1, abs=.04)
    assert result.i_pa_ma > 0 > result.i_pc_ma
    assert result.top_candidates[0].blank_evidence.state is EvidenceState.NOT_PROVIDED
    assert result.score_breakdown.identity.coverage < result.score_breakdown.reference_quality.coverage
    assert result.top_candidates[0].theoretical_half_peak_width_v == pytest.approx(.05652, abs=.00008)
    assert result.peak_half_width_v[0] == pytest.approx(.045 * np.sqrt(2 * np.log(2)), abs=.003)


def test_qualified_blank_releases_fc_when_temporal_reference_quality_is_verified():
    center = -.01328
    result = analyze_fc_peaks(sample(trace("sample", 1, (wave(center=center),)), trace("control", 0)))
    assert result.status is FcStatus.PASS
    assert result.evidence_level == 1
    assert result.e_half_v == pytest.approx(center, abs=.001)
    assert result.identity_score >= .80 and result.reference_quality_score >= .70
    assert result.evidence_coverage.qualified_blank
    assert result.evidence_coverage.independent_stability_evidence
    assert all(curve.curve.potential_v.shape == curve.blank_interpolated_ma.shape for curve in result.diagnostics.differential_curves)
    report = json.loads(to_json(result))
    assert report["diagnostics"]["prepared_spiked"]["trace"]["source"]["synthetic"]
    assert report["score_breakdown"]["identity"]["items"][0]["state"] == "NOT_PROVIDED"


def test_larger_reversible_and_irreversible_interferers_do_not_win_by_height():
    reversible = wave(.205, ipa=.32, sigma=.028)
    irreversible = wave(-.226, ipa=.24, ipc=0, sigma=.022)
    original = (reversible, irreversible)
    result = analyze_fc_peaks(sample(trace("sample", 1, (wave(), *original)), trace("control", 0, original)))
    assert result.status is FcStatus.PASS
    assert result.e_half_v == pytest.approx(.012, abs=.002)
    assert len(result.all_candidates) > 1
    assert any(abs(peak.measured_current_ma) > result.i_pa_ma * 1.5
               for peak in result.diagnostics.native_peaks if peak.measured_current_ma is not None)
    assert any(pair.blank_evidence.state is EvidenceState.CONTRADICTED for pair in result.all_candidates[1:])


def test_reversible_interference_without_fc_has_candidate_but_no_formal_reference():
    background = wave(.14, ipa=.25)
    result = analyze_fc_peaks(sample(trace("sample", 1, (background,)), trace("control", 0, (background,))))
    assert result.status is FcStatus.NO_FC_FOUND
    assert result.top_candidates[0].blank_evidence.state is EvidenceState.CONTRADICTED
    assert result.e_mid_candidate_v == pytest.approx(.14, abs=.002)
    assert result.e_half_v is None


def test_distinct_equal_candidate_pairs_remain_ambiguous_after_deduplication():
    first, second = wave(-.130, sigma=.038), wave(.154, sigma=.038)
    result = analyze_fc_peaks(sample(trace("sample", 1, (first, second)), trace("control", 0)))
    assert result.status is FcStatus.MULTI_PEAK_AMBIGUOUS
    assert result.e_half_v is None
    assert len({pair.pair_id for pair in result.all_candidates}) == len(result.all_candidates)
    independent = [pair for pair in result.all_candidates if pair.blank_evidence.state is EvidenceState.SUPPORTED]
    assert len(independent) == 2
    assert {round(pair.e_mid_candidate_v, 2) for pair in independent} == {-.13, .15}


def test_blank_support_and_poor_reference_are_distinct_outcomes():
    low_return = wave(ipc=.065)
    result = analyze_fc_peaks(sample(trace("sample", 1, (low_return,)), trace("control", 0)))
    assert result.status is FcStatus.FC_QUALITY_LOW
    assert result.identity_score >= .80
    assert result.e_half_v is None
    assert result.ipc_ipa_ratio == pytest.approx(.065 / .16, abs=.04)
    assert "FC_INSTABILITY_POSSIBLE" in codes(result)


def test_unknown_blank_conditions_allow_diagnostic_difference_but_gate_release():
    spiked = trace("sample", 1, (wave(),))
    control = replace(trace("control", 0), solvent_id=None, dilution_fraction=None)
    result = analyze_fc_peaks(sample(spiked, control))
    assert result.status is FcStatus.IDENTITY_UNCERTAIN
    assert result.e_mid_candidate_v is not None and result.e_half_v is None
    assert len(result.diagnostics.differential_curves) == 2
    assert {"solvent_id", "dilution_fraction"} <= set(result.diagnostics.blank_comparison.missing_fields)
    assert result.score_breakdown.identity.items[1].state is EvidenceState.UNUSABLE


def test_incompatible_blank_matrix_and_large_switch_change_prevent_subtraction():
    spiked = trace("sample", 1, (wave(),))
    control = replace(trace("control", 0, bounds=(-.34, .29)), solvent_id="acetonitrile")
    result = analyze_fc_peaks(sample(spiked, control))
    assert result.status is FcStatus.IDENTITY_UNCERTAIN
    assert "BLANK_MISMATCH" in codes(result)
    assert {"switching_potential", "solvent_id"} <= set(result.diagnostics.blank_comparison.incompatible_fields)
    assert not result.diagnostics.differential_curves


def test_peak_outside_common_potential_range_is_missing_evidence_not_counterevidence():
    spiked = trace("sample", 1, (wave(center=-.37),), bounds=(-.59, .38))
    control = trace("control", 0, bounds=(-.31, .37))
    result = analyze_fc_peaks(sample(spiked, control))
    assert result.diagnostics.blank_comparison.eligible
    assert result.e_mid_candidate_v == pytest.approx(-.37, abs=.003)
    assert result.top_candidates[0].blank_evidence.state is EvidenceState.UNUSABLE
    assert result.e_half_v is None


def test_blank_alignment_is_never_inferred_from_shifted_overlapping_peaks():
    background = wave(.183, ipa=.25, sigma=.030)
    spiked = trace("sample", 1, (wave(center=-.103), background))
    control = trace("control", 0, (background,), reference_shift=-.017)
    unchecked = analyze_fc_peaks(sample(spiked, control))
    assert {"DIFFERENTIAL_ARTIFACT", "REFERENCE_DRIFT", "FC_MATRIX_INTERACTION_POSSIBLE"} <= codes(unchecked)
    assert unchecked.e_half_v is None
    assert unchecked.diagnostics.blank_comparison.reference_alignment is None
    alignment = BlankReferenceAlignment(offset_blank_to_sample_v=.017, uncertainty_v=.001, basis="Independent check standard")
    checked = analyze_fc_peaks(sample(spiked, control, blank_reference_alignment=alignment))
    assert checked.status is FcStatus.PASS
    assert checked.e_half_v == pytest.approx(-.103, abs=.002)
    assert "REFERENCE_DRIFT_CORRECTED" in codes(checked)
    assert checked.diagnostics.blank_comparison.reference_alignment == alignment
    np.testing.assert_array_equal(control.trace.potential_v, checked.diagnostics.prepared_blank.trace.potential_v)


def test_independent_partial_ir_correction_precedes_common_grid_differencing():
    base = trace("config", 0).trace.metadata
    md_sample = replace(base, r_u_ohm=360, ir_compensation_status="partial", ir_compensation_fraction=.5)
    md_blank = replace(base, r_u_ohm=360, ir_compensation_status="partial", ir_compensation_fraction=.7)
    spiked = trace("sample", 1, (wave(),), metadata=md_sample)
    control = trace("control", 0, metadata=md_blank, step=.0014, bounds=(-.36, .357))
    result = analyze_fc_peaks(sample(spiked, control))
    assert result.status is FcStatus.PASS
    assert result.e_half_v == pytest.approx(.012, abs=.001)
    assert result.delta_ep_corr_v == pytest.approx(.06, abs=.002)
    assert result.delta_ep_raw_v > result.delta_ep_corr_v + .05
    assert result.diagnostics.prepared_spiked.ir.remaining_resistance_ohm == 180
    assert result.diagnostics.prepared_blank.ir.remaining_resistance_ohm == pytest.approx(108)
    assert result.diagnostics.raw_axis_peaks
    assert all(peak.potential_corr_v is None for peak in result.diagnostics.raw_axis_peaks)
    for item in result.diagnostics.differential_curves:
        interval = sorted(item.common_interval_v)
        assert item.curve.potential_v.min() >= interval[0]
        assert item.curve.potential_v.max() <= interval[1]
        assert not np.any(np.abs(item.curve.potential_v) > .36 + 1e-10)


def test_negative_corrected_separation_is_not_hidden_by_absolute_value():
    metadata = replace(trace("config", 0).trace.metadata, r_u_ohm=260.)
    spiked = trace("sample", 1, (wave(separation=-.025),), metadata=metadata)
    result = analyze_fc_peaks(sample(spiked))
    assert result.delta_ep_raw_v > 0
    assert result.delta_ep_corr_v == pytest.approx(-.025, abs=.002)
    assert {"FC_NONPOSITIVE_PEAK_SEPARATION", "OVERCOMPENSATION_POSSIBLE"} <= codes(result)
    assert result.e_half_v is None


def test_unverified_ir_preserves_exported_candidate_and_leaves_corrected_fields_empty():
    metadata = replace(trace("config", 0).trace.metadata, ir_compensation_status="unknown")
    result = analyze_fc_peaks(sample(trace("sample", 1, (wave(),), metadata=metadata)))
    assert "IR_COMPENSATION_UNKNOWN" in codes(result)
    assert result.e_half_raw_v == pytest.approx(.012, abs=.001)
    assert result.e_half_corr_v is result.e_half_v is result.delta_ep_corr_v is None


@pytest.mark.parametrize("time", [True, False])
def test_cathodic_background_can_choose_empirical_decay_with_real_or_inferred_time(time):
    decay = lambda elapsed: .23 * np.exp(-elapsed / 2.7)
    spiked = trace("sample", 1, (wave(ipa=.20, ipc=.20),), switch_decay=decay, time=time, baseline_slope=0)
    result = analyze_fc_peaks(sample(spiked))
    pair = result.top_candidates[0]
    fitted = pair.cathodic.baseline.selected
    assert fitted.method in ("exponential", "cottrell")
    assert fitted.time_basis == ("measured" if time else "scan_rate")
    assert fitted.time_parameter_s > 0
    assert pair.cathodic.corrected_current_ma == pytest.approx(-.20, abs=.015)


def test_sparse_peak_top_keeps_discrete_candidate_for_review():
    result = analyze_fc_peaks(sample(trace("sample", 1, (wave(),), step=.018)))
    assert result.e_mid_candidate_v is not None
    assert "PEAK_REFINEMENT_FAILED" in codes(result)
    assert result.e_half_v is None


def test_tilted_background_can_hide_raw_extrema_but_not_a_supported_local_peak():
    spiked = trace("sample", 1, (wave(ipa=.10, sigma=.048),), baseline_slope=1.38)
    result = analyze_fc_peaks(sample(spiked))
    assert result.e_mid_candidate_v == pytest.approx(.012, abs=.002)
    assert result.delta_ep_corr_v == pytest.approx(.060, abs=.004)
    assert all(peak.proposal == "local_detrending"
               for peak in (result.top_candidates[0].anodic, result.top_candidates[0].cathodic))
    assert result.e_half_v is None


def test_nicholson_ratio_uses_original_switch_current_and_is_separate_from_baseline_ratio():
    native = trace("sample", 1, (wave(),))
    v = native.trace.potential_v
    apex = int(np.argmax(v))
    anodic = np.arange(v.size) <= apex
    post_peak = np.maximum(v - .042, 0)
    added = np.where(anodic, .026 * (1 - np.exp(-25 * post_peak)), 0)
    waveform = replace(native, trace=replace(native.trace, current_a=native.trace.current_a + added / 1000))
    result = analyze_fc_peaks(sample(waveform))
    pair, = result.top_candidates
    selected = result.diagnostics.spiked_selection
    baseline = pair.anodic.baseline.selected
    switch_i = selected.switch_current_ma - baseline.intercept_ma - baseline.coefficient * selected.switch_analysis_v
    reverse_i = (baseline.intercept_ma + baseline.coefficient * pair.cathodic.potential_v
                 - pair.cathodic.measured_current_ma)
    assert pair.nicholson_current_ratio == pytest.approx(
        reverse_i / pair.anodic.corrected_current_ma + .485 * switch_i / pair.anodic.corrected_current_ma + .086
    )
    assert pair.nicholson_current_ratio != pytest.approx(result.ipc_ipa_ratio)
    assert result.e_half_v is None


def test_cycle_2_preference_uses_measured_adjacent_cycle_stability():
    spiked = trace("sample", 1, (wave(),), cycles=3, drift_bound=None)
    control = trace("control", 0, cycles=3, drift_bound=None)
    result = analyze_fc_peaks(sample(spiked, control))
    assert result.status is FcStatus.PASS
    assert result.diagnostics.spiked_selection.cycle_index == 2
    assert result.diagnostics.blank_selection.cycle_index == 2
    assert result.top_candidates[0].cycle_evidence.compared_cycles == (1, 3)
    assert result.top_candidates[0].cycle_evidence.stable
    assert result.evidence_coverage.temporal_stability_verified
    assert not result.evidence_coverage.independent_stability_evidence
    overridden = analyze_fc_peaks(sample(spiked, control), FcConfig(cycle_index=3))
    assert overridden.diagnostics.spiked_selection.cycle_index == 3
    missing = analyze_fc_peaks(sample(spiked, control), FcConfig(cycle_index=5))
    assert missing.status is FcStatus.INVALID_DATA
    assert "FC_REQUESTED_CYCLE_UNAVAILABLE" in codes(missing)


def test_second_cycle_is_not_declared_stable_when_midpoint_moves():
    wave_sets = [(wave(center=.012),), (wave(center=.025),), (wave(center=.012),)]
    spiked = trace("sample", 1, cycles=3, per_cycle=wave_sets, drift_bound=None)
    result = analyze_fc_peaks(sample(spiked, trace("control", 0, cycles=3)))
    assert result.status is FcStatus.FC_QUALITY_LOW
    assert "FC_CYCLE_MIDPOINT_DRIFT" in codes(result)
    assert result.top_candidates[0].cycle_evidence.midpoint_span_v == pytest.approx(.013, abs=.002)
    assert result.e_half_v is None
