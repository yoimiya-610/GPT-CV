from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from electrochem.core import read_trace
from electrochem.simulation import (
    ESW_SCENARIO_IDS, FC_SCENARIO_IDS, INDEPENDENT_ESW_IDS, INDEPENDENT_FC_IDS, generate_esw_case, generate_fc_case,
    independent_esw_case, independent_fc_case,
)
from electrochem.simulation.benchmark import evaluate_cases, measure_case, summarize
from electrochem.simulation.datasets import export_case
from electrochem.simulation.fixtures import reference_crossings
from electrochem.visualization import plot_esw_diagnostics, plot_fc_diagnostics


@pytest.mark.parametrize("case_id", ESW_SCENARIO_IDS)
def test_parametric_esw_catalogue(case_id):
    fixture = generate_esw_case(case_id)
    row, result = measure_case(fixture)
    assert fixture.data.trace.source.synthetic
    assert not row.missing_expected_qc
    assert row.released == row.expected_release
    if row.expected_local_peaks:
        assert row.correctly_classified_local_peaks == row.expected_local_peaks
    if row.released and row.noise <= .002:
        assert abs(row.effective_boundary_error_v) <= .020
    if row.released and row.noise > .002:
        assert row.effective_threshold == (result.threshold_used_ma_cm2 or result.threshold_used_ma)
        assert row.effective_boundary_error_v is not None


@pytest.mark.parametrize("case_id", FC_SCENARIO_IDS)
def test_parametric_fc_catalogue(case_id):
    fixture = generate_fc_case(case_id)
    row, result = measure_case(fixture)
    assert fixture.data.traces[0].trace.source.synthetic
    assert not row.missing_expected_qc
    assert row.released == row.expected_release
    if row.released:
        assert row.official_assignment_correct
        assert abs(row.official_midpoint_error_v) <= .002
    if case_id == "fc_ideal":
        assert max(abs(error) for error in row.peak_errors_v) < .001
    if case_id == "fc_missing_reference_calibration":
        assert result.e_half_v is not None
        assert result.e_li_vs_fc_v is None


@pytest.mark.parametrize("case_id", INDEPENDENT_ESW_IDS)
def test_independent_esw_acceptance(case_id):
    fixture = independent_esw_case(case_id)
    row, _ = measure_case(fixture)
    assert fixture.parameters["reference_conservation"]["maximum_budget_error_mol_m2"] < 1e-11
    assert row.released == row.expected_release
    if row.released:
        assert abs(row.effective_boundary_error_v) <= .020
    else:
        assert fixture.truth.sustained_onset_v is None
        assert fixture.parameters["final_active_fraction"] < .10


@pytest.mark.parametrize("case_id", INDEPENDENT_FC_IDS)
def test_independent_cv_acceptance(case_id):
    fixture = independent_fc_case(case_id)
    row, result = measure_case(fixture)
    assert row.released == row.expected_release
    if row.released:
        assert row.official_assignment_correct
        assert abs(row.official_midpoint_error_v) <= .002
        assert max(abs(error) for error in row.peak_errors_v) < .001
    else:
        assert "FC_INSTABILITY_POSSIBLE" in {flag.code for flag in result.qc_flags}


@pytest.mark.parametrize("seed", [101, 203, 509])
def test_held_out_seeds_keep_ideal_outputs_at_moderate_noise(seed):
    esw = generate_esw_case("esw_clean_anodic", seed, noise_sigma=.004, step_v=.002)
    fc = generate_fc_case("fc_ideal", seed, noise_ma=.001, step_v=.0015)
    rows, failures = evaluate_cases((esw, fc))
    assert not failures
    first, second = rows
    assert first.released
    assert abs(first.effective_boundary_error_v) <= .020
    assert second.released and second.official_assignment_correct
    assert abs(second.official_midpoint_error_v) <= .002


def test_exact_synthetic_seed_and_truth_independent_of_noise():
    a = generate_esw_case("esw_nonuniform", 287)
    b = generate_esw_case("esw_nonuniform", 287)
    other_seed = generate_esw_case("esw_nonuniform", 289)
    np.testing.assert_array_equal(a.data.trace.current_density_ma_cm2, b.data.trace.current_density_ma_cm2)
    assert not np.allclose(a.data.trace.current_density_ma_cm2, other_seed.data.trace.current_density_ma_cm2)
    np.testing.assert_array_equal(a.truth.faradaic, other_seed.truth.faradaic)
    noisier = generate_esw_case("esw_nonuniform", 287, noise_sigma=.025)
    np.testing.assert_array_equal(a.truth.faradaic, noisier.truth.faradaic)
    assert a.truth.threshold != noisier.truth.threshold


def test_segment_quadrature_reference_rejects_a_late_long_gap_and_retains_short_dropout():
    x = np.linspace(0, 1, 2001)
    y = np.where(x >= .4, .20, .0)
    y[(x >= .60) & (x <= .604)] = 0.0
    first, sustained = reference_crossings(3 - x, y, .10)
    assert sustained == pytest.approx(first, abs=1e-12)
    y[(x >= .60) & (x <= .66)] = 0.0
    first, sustained = reference_crossings(3 - x, y, .10)
    assert sustained < first - .20


def test_batch_isolates_input_failure_and_records_coverage_and_false_release():
    esw = generate_esw_case("esw_clean_anodic")
    absent = generate_fc_case("fc_absent_reversible_interference")
    missing = replace(esw, case_id="malformed", data=None)
    rows, errors = evaluate_cases((missing, esw, absent))
    assert [item.case_id for item in errors] == ["malformed"]
    assert [item.case_id for item in rows] == [esw.case_id, absent.case_id]
    metrics = summarize(rows)
    assert metrics["ESW"]["output_coverage"] == 1
    assert metrics["Fc"]["output_coverage"] == 0
    assert metrics["Fc"]["correct_rejection_rate"] == 1
    assert metrics["Fc"]["official_assignment_accuracy"] is None


@pytest.mark.parametrize("factory,key", [(generate_esw_case, "esw_ir_axis_distortion"), (generate_fc_case, "fc_partial_ir")])
def test_synthetic_manifest_csv_round_trip_and_hash(tmp_path, factory, key):
    case = factory(key, seed=93)
    path = export_case(case, tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    file_info = manifest["traces"][0]
    csv = path.parent / file_info["file"]
    assert manifest["synthetic"] and manifest["seed"] == 93
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == file_info["sha256"]
    original = case.data.trace if hasattr(case.data, "trace") else case.data.traces[0].trace
    trace = read_trace(csv, metadata=original.metadata, synthetic=True)
    np.testing.assert_allclose(trace.potential_v, original.potential_v)
    np.testing.assert_allclose(trace.programmed_potential_v, original.programmed_potential_v)
    np.testing.assert_allclose(trace.time_s, original.time_s)
    if original.current_a is not None:
        np.testing.assert_allclose(trace.current_a, original.current_a)
    if original.current_density_ma_cm2 is not None:
        np.testing.assert_allclose(trace.current_density_ma_cm2, original.current_density_ma_cm2)
    assert manifest["truth"]["publish_expected"] == case.truth.publish_expected


@pytest.mark.parametrize(
    "factory,key,plot",
    [(generate_esw_case, "esw_peak_wall_overlap", plot_esw_diagnostics),
     (generate_fc_case, "fc_concentration_response", plot_fc_diagnostics)],
)
def test_diagnostic_svg_preserves_synthetic_label(tmp_path, factory, key, plot):
    case = factory(key)
    _, result = measure_case(case)
    target = plot(case.data, result, tmp_path / f"{key}.svg", style="monochrome")
    svg = target.read_text(encoding="utf-8")
    assert "<svg" in svg
    assert "Synthetic Data" in svg
