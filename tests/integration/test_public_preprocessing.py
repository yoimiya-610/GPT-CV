import json

import numpy as np

from electrochem.core import (
    TraceMetadata,
    continuous_segments,
    prepare_trace,
    read_trace,
    smooth_and_differentiate,
    to_json,
)


def test_csv_to_ir_corrected_nonuniform_derivative_and_report(tmp_path):
    index = np.arange(61)
    interface_v = 3.2 + 0.001 * index + 0.0002 * np.sin(index)
    current_a = 0.0001 + 0.0004 * (interface_v - 3.2) + 0.001 * (interface_v - 3.2) ** 2
    raw_v = interface_v + 40 * current_a
    source = tmp_path / "synthetic-lsv.csv"
    rows = [
        f"{sample},{raw * 1000:.12f},{current * 1e6:.12f},{raw:.15f}"
        for sample, raw, current in zip(index, raw_v, current_a)
    ]
    source.write_text("time_ms,Ewe/mV,I/µA,programmed_potential_v\n" + "\n".join(rows), encoding="utf8")
    metadata = TraceMetadata(
        r_u_ohm=80, ir_compensation_status="partial", ir_compensation_fraction=0.5,
        reference_electrode="Li/Li+", electrode_area_cm2=0.2,
    )
    trace = read_trace(source, metadata=metadata, synthetic=True)
    prepared = prepare_trace(trace, direction="anodic")
    branch, = prepared.branches
    segment, = continuous_segments(branch, "current_a").segments
    result = smooth_and_differentiate(segment.potential_v, segment.values)
    assert branch.axis_basis == "ir_corrected"
    assert result.method == "local_polynomial"
    np.testing.assert_allclose(trace.potential_v, raw_v, atol=1e-12)
    np.testing.assert_allclose(segment.potential_v, interface_v, atol=1e-12)
    np.testing.assert_allclose(result.first_derivative, 0.0004 + 0.002 * (interface_v - 3.2), atol=1e-11)
    report = json.loads(to_json(prepared))
    assert report["trace"]["source_rows"][0] == 2
    assert report["trace"]["source"]["synthetic"] is True
    assert report["ir"]["remaining_resistance_ohm"] == 40
    assert report["config"]["signal"]["sg_window_v"] == 0.020
