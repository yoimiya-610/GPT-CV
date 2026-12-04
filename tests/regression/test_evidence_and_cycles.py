from dataclasses import replace

import numpy as np
import pytest
from openpyxl import Workbook

from electrochem.core import CVTrace, ImportConfig, TraceData, read_trace
from electrochem.esw import analyze_esw_window
from electrochem.fc import EvidenceState, FcConfig, FcStatus, analyze_fc_peaks
from electrochem.fc.cycles import prepare_cv
from electrochem.simulation import generate_esw_case, generate_fc_case
from electrochem.visualization import plot_fc_diagnostics


def _with_origin(cv, synthetic):
    return replace(cv, trace=replace(cv.trace, source=replace(cv.trace.source, synthetic=synthetic)))


def test_distinct_sheets_can_supply_spike_and_blank_from_one_workbook(tmp_path):
    data = generate_fc_case("fc_ideal").data
    spike, = data.traces
    blank = data.blank_cv
    book = Workbook()
    book.active.title = "Spike"
    for sheet, item in ((book.active, spike), (book.create_sheet("Blank"), blank)):
        trace = item.trace
        sheet.append(("E_V", "I_A", "time_s", "programmed_potential_v"))
        for row in zip(trace.potential_v, trace.current_a, trace.time_s, trace.programmed_potential_v):
            sheet.append(tuple(float(value) for value in row))
    file = tmp_path / "controls.xlsx"
    book.save(file)
    book.close()
    records = [replace(item, trace=read_trace(file, ImportConfig(sheet_name=sheet),
                                             metadata=item.trace.metadata, synthetic=True))
               for item, sheet in ((spike, "Spike"), (blank, "Blank"))]
    assert records[0].trace.source.sha256 == records[1].trace.source.sha256
    np.testing.assert_array_equal(records[0].trace.source_rows, records[1].trace.source_rows)
    qualified = analyze_fc_peaks(replace(data, traces=(records[0],), blank_cv=records[1]))
    assert qualified.e_half_v is not None
    reloaded = read_trace(file, ImportConfig(sheet_name="Spike"), metadata=blank.trace.metadata, synthetic=True)
    same_sheet = replace(records[1], trace=reloaded)
    reused = analyze_fc_peaks(replace(data, traces=(records[0],), blank_cv=same_sheet))
    assert reused.e_half_v is None
    assert "shared_acquisition" in reused.diagnostics.blank_comparison.incompatible_fields


def test_mixed_source_origins_cannot_release_a_reference_from_a_simulated_control(tmp_path):
    data = generate_fc_case("fc_ideal").data
    mixed = replace(data, traces=(_with_origin(data.traces[0], False),))
    result = analyze_fc_peaks(mixed)
    assert result.e_half_v is None
    assert "data_origin" in result.diagnostics.blank_comparison.incompatible_fields
    assert not result.diagnostics.differential_curves
    plot = plot_fc_diagnostics(mixed, result, tmp_path / "mixed.svg")
    assert "Includes Synthetic Data" in plot.read_text(encoding="utf-8")


def test_simulated_concentration_series_is_excluded_from_experimental_attribution():
    data = generate_fc_case("fc_concentration_response").data
    mixed = replace(data, traces=tuple(_with_origin(item, False) for item in data.traces))
    result = analyze_fc_peaks(mixed)
    assert result.e_half_v is None
    assert any("data_origin" in trace.reasons for trace in result.diagnostics.cross_experiment.admissions)


def test_mixed_source_origins_cannot_define_a_two_sided_window():
    anodic = generate_esw_case("esw_clean_anodic").data
    cathodic = generate_esw_case("esw_clean_cathodic").data
    cathodic = replace(cathodic, formulation_id=anodic.formulation_id,
                      trace=replace(cathodic.trace, source=replace(cathodic.trace.source, synthetic=False)))
    result = analyze_esw_window(anodic, cathodic)
    assert result.sustained.width_v is None
    assert not result.conditions.comparable
    assert "data_origin" in result.conditions.mismatches


def _cathodic_first(cv):
    trace = cv.trace
    vertex = int(np.argmax(trace.programmed_potential_v))
    indices = np.r_[np.arange(vertex, trace.potential_v.size), np.arange(1, vertex + 1)]
    return replace(cv, trace=replace(trace, potential_v=trace.potential_v[indices], current_a=trace.current_a[indices],
                                     programmed_potential_v=trace.programmed_potential_v[indices]))


def test_complete_cathodic_first_cycle_keeps_the_signed_pair_and_turning_point():
    baseline = generate_fc_case("fc_ideal").data
    reversed_order = replace(baseline, traces=(_cathodic_first(baseline.traces[0]),), blank_cv=_cathodic_first(baseline.blank_cv))
    original = analyze_fc_peaks(baseline)
    result = analyze_fc_peaks(reversed_order)
    assert result.status is FcStatus.PASS
    assert result.e_half_v == pytest.approx(original.e_half_v, abs=.0002)
    pair = result.top_candidates[0]
    selected = result.diagnostics.spiked_selection
    assert pair.cathodic.source_index < selected.switch_source_index < pair.anodic.source_index
    assert pair.delta_ep_corr_v > 0
    assert selected.switch_exported_v == pytest.approx(-.38)


def test_cathodic_first_cycles_preserve_scan_rate_and_independent_repeat_evidence():
    data = generate_fc_case("fc_diffusion_scan_rates").data
    primary, *rates = data.traces
    replicate = replace(generate_fc_case("fc_ideal", seed=7).data.traces[0],
                        trace_id="independent-repeat", replicate_id="repeat-b")
    data = replace(data, traces=(replace(primary, replicate_id="repeat-a"), *rates, replicate))
    anodic_first = analyze_fc_peaks(data)
    cathodic_first = analyze_fc_peaks(replace(
        data, traces=tuple(_cathodic_first(item) for item in data.traces), blank_cv=_cathodic_first(data.blank_cv),
    ))
    first = anodic_first.top_candidates[0].cross_validation
    reversed_order = cathodic_first.top_candidates[0].cross_validation
    assert first.scan_rate.state is reversed_order.scan_rate.state is EvidenceState.SUPPORTED
    assert [point.scan_rate_v_s for point in reversed_order.scan_rate.points] == pytest.approx([.02, .05, .10])
    assert first.independent_repeats.state is reversed_order.independent_repeats.state is EvidenceState.SUPPORTED
    assert reversed_order.independent_repeats.midpoint_span_v == pytest.approx(
        first.independent_repeats.midpoint_span_v,
    )
    assert cathodic_first.e_half_v == pytest.approx(anodic_first.e_half_v, abs=.0002)


def test_peak_windows_clip_sweeps_shared_by_adjacent_cycles():
    one = [0, .01, .02, .03, .02, .01, 0, -.01, -.02, -.03, -.02, -.01]
    axis = np.r_[one, one, 0.0, .01]
    trace = TraceData(potential_v=axis, current_a=np.zeros(axis.size))
    prepared = prepare_cv(CVTrace(trace_id="CV", trace=trace), FcConfig(), "spiked", desired_cycle=1)
    assert tuple(window.cycle_index for window in prepared.windows) == (1, 2)
    for window, cycle in zip(prepared.windows, prepared.prepared.cycles):
        assert cycle.start_source_index <= window.first.source_indices[0]
        assert window.second.source_indices[-1] <= cycle.end_source_index
        assert window.first.source_indices[-1] == window.second.source_indices[0]
