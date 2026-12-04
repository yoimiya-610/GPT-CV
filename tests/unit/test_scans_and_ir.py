import numpy as np
import pytest

from electrochem.core import (
    Direction,
    TraceData,
    TraceMetadata,
    apply_ir,
    continuous_segments,
    prepare_trace,
    validate_trace,
)


def codes(result):
    return {flag.code for flag in result.qc_flags}


def test_ir_uses_signed_total_current_and_only_remaining_resistance():
    metadata = TraceMetadata(
        r_u_ohm=100.0, ir_compensation_status="partial", ir_compensation_fraction=0.5,
    )
    trace = TraceData.from_measurements(
        potential_v=[0.1, 0.2, 0.3], current_ma=[-4, 0, 4],
        current_density_ma_cm2=[6, 6, 6], metadata=metadata,
    )
    result = apply_ir(trace)
    assert result.remaining_resistance_ohm == 50.0
    np.testing.assert_allclose(result.remaining_drop_v, [-0.2, 0, 0.2])
    np.testing.assert_allclose(result.potential_corr_v, [0.3, 0.2, 0.1])
    assert result.max_abs_remaining_drop_v == pytest.approx(0.2)
    assert "HIGH_IR_DROP" in codes(result)
    np.testing.assert_allclose(trace.potential_v, [0.1, 0.2, 0.3])


def test_ir_uses_explicit_instrument_resistance_when_available():
    metadata = TraceMetadata(
        r_u_ohm=120, ir_compensation_status="partial", ir_compensation_fraction=0.5,
        instrument_compensation_ohm=40,
    )
    trace = TraceData.from_measurements(potential_v=[0.1, 0.2], current_ma=[1, -1], metadata=metadata)
    result = apply_ir(trace)
    assert result.remaining_resistance_ohm == 80
    assert "IR_COMPENSATION_AMOUNT_DISAGREEMENT" in codes(result)
    np.testing.assert_allclose(result.potential_corr_v, [0.02, 0.28])


def test_density_compensation_and_missing_area():
    density_only = dict(potential_v=[0.1, 0.2], current_density_ma_cm2=[-2.5, 2.5])
    with_area = TraceData.from_measurements(**density_only, metadata=TraceMetadata(
        r_u_ohm=100, electrode_area_cm2=0.2, ir_compensation_status="none",
    ))
    np.testing.assert_allclose(apply_ir(with_area).potential_corr_v, [0.15, 0.15])
    no_area = TraceData.from_measurements(**density_only, metadata=TraceMetadata(
        r_u_ohm=100, ir_compensation_status="none",
    ))
    assert apply_ir(no_area).potential_corr_v is None
    assert "IR_TOTAL_CURRENT_UNAVAILABLE" in codes(apply_ir(no_area))
    assert validate_trace(no_area).current_a is None


@pytest.mark.parametrize(
    ("metadata", "code"),
    [
        (TraceMetadata(r_u_ohm=100), "IR_COMPENSATION_UNKNOWN"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="partial"), "IR_FRACTION_MISSING"),
        (TraceMetadata(ir_compensation_status="none"), "IR_RESISTANCE_MISSING"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="none", ir_compensation_fraction=0.5), "IR_METADATA_CONFLICT"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="full", instrument_compensation_ohm=40), "IR_METADATA_CONFLICT"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="full", instrument_compensation_ohm=0), "IR_METADATA_CONFLICT"),
        (TraceMetadata(ir_compensation_status="full", instrument_compensation_ohm=40), "IR_RESISTANCE_MISSING"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="full", instrument_compensation_ohm=130),
         "OVERCOMPENSATION_POSSIBLE"),
        (TraceMetadata(r_u_ohm=100, ir_compensation_status="full", instrument_compensation_ohm=40),
         "IR_METADATA_CONFLICT"),
    ],
)
def test_ir_unavailable_or_conflicting_metadata_preserves_export(metadata, code):
    trace = TraceData.from_measurements(potential_v=[0.1, 0.2], current_ma=[-1, 1], metadata=metadata)
    result = apply_ir(trace)
    assert result.potential_corr_v is None
    assert code in codes(result)
    np.testing.assert_equal(trace.potential_v, [0.1, 0.2])


def test_full_ir_status_does_not_correct_again():
    trace = TraceData.from_measurements(
        potential_v=[0.1, 0.2], current_ma=[-1, 1],
        metadata=TraceMetadata(r_u_ohm=100, ir_compensation_status="full"),
    )
    result = apply_ir(trace)
    np.testing.assert_equal(result.potential_corr_v, trace.potential_v)
    assert result.remaining_resistance_ohm == 0


def test_inconsistent_current_channels_have_a_quality_finding():
    trace = TraceData.from_measurements(
        potential_v=[0.10, 0.11], current_ma=[0.1, 0.2], current_density_ma_cm2=[1.0, 1.0],
        metadata=TraceMetadata(electrode_area_cm2=0.1),
    )
    result = validate_trace(trace)
    flag = next(flag for flag in result.qc_flags if flag.code == "CURRENT_CHANNEL_DISAGREEMENT")
    assert flag.source_row == 2


def test_nonfinite_paired_current_samples_are_flagged_without_comparison_warning():
    trace = TraceData(
        potential_v=[.1, .2, .3], current_a=[float("inf"), .001, .002],
        current_density_ma_cm2=[float("inf"), 1.0, 2.0], metadata=TraceMetadata(electrode_area_cm2=1.0),
    )
    quality = validate_trace(trace)
    assert "INVALID_CURRENT" in codes(quality)
    assert "CURRENT_CHANNEL_DISAGREEMENT" not in codes(quality)


def test_cv_programmed_axis_and_held_switch_use_acquisition_order():
    program = np.array([0, 0.01, 0.02, 0.03, 0.03, 0.03, 0.02, 0.01, 0])
    trace = TraceData.from_measurements(
        potential_v=program, current_ma=np.arange(program.size), programmed_potential_v=program,
        time_s=np.arange(program.size),
    )
    result = prepare_trace(trace)
    assert [b.direction for b in result.branches] == [Direction.ANODIC, Direction.CATHODIC]
    assert result.branches[0].source_indices[-1] == result.branches[1].source_indices[0] == 5
    assert "REPEATED_POTENTIAL_OR_HOLD" in codes(result)
    assert len(result.cycles) == 1
    assert result.cycles[0].complete


def test_cv_started_inside_window_counts_cycles_using_return_crossings():
    axis = np.array([0, 0.01, 0.02, 0.03, 0.02, 0.01, 0, -0.01, -0.02, -0.03,
                     -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.02, 0.01, 0, -0.01, -0.02, -0.03,
                     -0.02, -0.01, 0, 0.01])
    trace = TraceData.from_measurements(potential_v=axis, current_ma=np.zeros_like(axis))
    result = prepare_trace(trace)
    assert [(cycle.start_source_index, cycle.end_source_index, cycle.complete) for cycle in result.cycles] == [
        (0, 12, True), (12, 24, True), (24, 25, False),
    ]
    assert result.cycles[0].branch_indexes[-1] == result.cycles[1].branch_indexes[0]


def test_small_backstep_does_not_create_cv_reversal():
    axis = [0, 0.01, 0.02, 0.019, 0.03, 0.04, 0.03, 0.02, 0.01, 0]
    trace = TraceData.from_measurements(potential_v=axis, current_ma=np.zeros(len(axis)))
    result = prepare_trace(trace)
    assert [branch.direction for branch in result.branches] == [Direction.ANODIC, Direction.CATHODIC]
    assert "NONMONOTONIC_SCAN" in codes(result)
    assert result.branches[0].potential_v[3] == 0.019


def test_time_reset_and_duplicate_points_never_reorder_the_scan():
    trace = TraceData.from_measurements(
        potential_v=[0, .001, .001, .002, .003, .004, .005],
        current_ma=[0, 1, 1, 2, 3, 4, 5], time_s=[0, 1, 1, 2, 0, 1, 2],
    )
    result = prepare_trace(trace, direction="anodic")
    assert {"TIME_NOT_MONOTONIC", "DUPLICATE_SAMPLE"} <= codes(result)
    assert [branch.source_indices.tolist() for branch in result.branches] == [[0, 1, 3], [4, 5, 6]]
    assert [branch.source_rows.tolist() for branch in result.branches] == [[1, 2, 4], [5, 6, 7]]
    np.testing.assert_equal(trace.time_s, [0, 1, 1, 2, 0, 1, 2])


def test_missing_time_and_conflicting_timestamp_break_acquisition():
    trace = TraceData.from_measurements(
        potential_v=np.arange(8) * 0.001, current_ma=np.arange(8),
        time_s=[0, 1, 1, 2, np.nan, 4, 5, 6],
    )
    result = prepare_trace(trace, direction="anodic")
    assert {"CONFLICTING_TIMESTAMP", "INVALID_TIME"} <= codes(result)
    assert [branch.source_indices.tolist() for branch in result.branches] == [[0, 1], [2, 3], [5, 6, 7]]


def test_entirely_missing_optional_time_and_program_leave_voltage_scan_usable():
    trace = TraceData.from_measurements(
        potential_v=[0, .001, .002], current_ma=[0, 1, 2],
        time_s=[np.nan] * 3, programmed_potential_v=[np.nan] * 3,
    )
    result = prepare_trace(trace, direction="anodic")
    assert {"TIME_CHANNEL_UNAVAILABLE", "PROGRAMMED_POTENTIAL_UNAVAILABLE"} <= codes(result)
    assert len(result.branches) == 1
    np.testing.assert_equal(result.branches[0].potential_v, trace.potential_v)


def test_ir_created_folds_keep_both_axes_and_require_review():
    axis = np.linspace(0.0, 0.025, 6)
    trace = TraceData.from_measurements(
        potential_v=axis, current_ma=[0, 0, 1, -1, 0, 0],
        metadata=TraceMetadata(r_u_ohm=50, ir_compensation_status="none"),
    )
    result = prepare_trace(trace, direction="anodic")
    branch, = result.branches
    assert {"IR_AXIS_DISTORTED", "IR_AXIS_NONMONOTONIC"} <= codes(branch)
    assert branch.axis_basis == "exported"
    assert branch.axis_check.severe
    np.testing.assert_allclose(branch.potential_v, axis)
    assert np.any(np.diff(branch.potential_corr_v) < 0)


def test_short_current_gap_is_traced_and_long_gap_remains_separate():
    trace = TraceData.from_measurements(
        potential_v=np.arange(9) * 0.001, current_ma=[0, 1, np.nan, 3, np.nan, np.nan, 6, 7, 8],
    )
    branch, = prepare_trace(trace, direction="anodic").branches
    result = continuous_segments(branch, "current_a")
    assert len(result.segments) == 2
    np.testing.assert_allclose(result.segments[0].values, np.arange(4) / 1000)
    np.testing.assert_equal(result.segments[0].interpolated, [False, False, True, False])
    assert np.isnan(trace.current_a[2])
    assert {"SHORT_CURRENT_GAP_INTERPOLATED", "CURRENT_GAP_NOT_BRIDGED"} <= codes(result)


def test_large_measured_axis_gap_also_splits_the_signal():
    axis = np.r_[np.arange(0, 5), np.arange(100, 105)] * 0.001
    trace = TraceData.from_measurements(potential_v=axis, current_ma=axis)
    branch, = prepare_trace(trace, direction="anodic").branches
    result = continuous_segments(branch, "current_a")
    assert [segment.source_indices.tolist() for segment in result.segments] == [
        list(range(5)), list(range(5, 10)),
    ]
    assert "SIGNAL_AXIS_DISCONTINUITY" in codes(result)
