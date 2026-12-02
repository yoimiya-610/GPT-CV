import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from yaml.constructor import ConstructorError

from electrochem.core import (
    CVInput,
    CVTrace,
    CommonConfig,
    ImportConfig,
    TraceData,
    TraceError,
    TraceMetadata,
    load_common_config,
    read_trace,
    to_json,
)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|", " "])
def test_delimiters_units_and_raw_provenance(tmp_path, delimiter):
    source = tmp_path / "scan.txt"
    header = delimiter.join(("Ewe/mV", "I/µA", "time_ms", "commanded_potential_v"))
    rows = [delimiter.join(row) for row in [("1", "-30", "1000", "0.002"), ("2", "40", "2000", "0.003")]]
    payload = "\ufeff" + "\n".join([header, *rows]) + "\n"
    source.write_bytes(payload.encode())
    result = read_trace(source)
    np.testing.assert_allclose(result.potential_v, [0.001, 0.002])
    np.testing.assert_allclose(result.current_a, [-3e-5, 4e-5])
    np.testing.assert_allclose(result.time_s, [1.0, 2.0])
    np.testing.assert_allclose(result.programmed_potential_v, [0.002, 0.003])
    np.testing.assert_array_equal(result.source_rows, [2, 3])
    assert result.source.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result.source.raw_rows[0] == ("1", "-30", "1000", "0.002")
    assert result.source.conversions[1].original_unit == "µA"


def test_explicit_column_mapping_decimal_and_header_offset(tmp_path):
    source = tmp_path / "import.csv"
    source.write_bytes("instrument\nX;Y\n0,3;-2,5\n0,4;3,5\n".encode())
    cfg = ImportConfig(
        header_row=2, decimal_separator=",", column_map={"potential": "X", "current_density": "Y"},
        units={"potential": "V", "current_density": "A/m²"},
    )
    trace = read_trace(source, cfg)
    assert trace.current_a is None
    np.testing.assert_allclose(trace.current_density_ma_cm2, [-0.25, 0.35])
    np.testing.assert_array_equal(trace.source_rows, [3, 4])


def test_explicit_mapping_reserves_a_column_before_auto_detection(tmp_path):
    source = tmp_path / "mapping.csv"
    source.write_text("potential/V,Ewe/V,current/A\n0.1,1.0,0.01\n0.2,2.0,0.02\n", encoding="utf-8")
    trace = read_trace(source, ImportConfig(column_map={"programmed_potential": "Ewe/V"}))
    np.testing.assert_equal(trace.potential_v, [0.1, 0.2])
    np.testing.assert_equal(trace.programmed_potential_v, [1.0, 2.0])
    with pytest.raises(TraceError, match="COLUMN_REUSED"):
        read_trace(source, ImportConfig(column_map={"potential": "Ewe/V", "programmed_potential": "Ewe/V"}))


def test_custom_unit_suffixes_are_validated_before_scaling(tmp_path):
    source = tmp_path / "custom.csv"
    source.write_text("Axis/mV,Response/µA,Ticks_ms\n500,5,0\n501,6,1\n", encoding="utf-8")
    mapping = {"potential": "Axis/mV", "current": "Response/µA", "time": "Ticks_ms"}
    trace = read_trace(source, ImportConfig(column_map=mapping))
    np.testing.assert_allclose(trace.potential_v, [.5, .501])
    np.testing.assert_allclose(trace.current_a, [5e-6, 6e-6])
    np.testing.assert_allclose(trace.time_s, [0, .001])
    with pytest.raises(TraceError, match="UNIT_CONFLICT") as exc:
        read_trace(source, ImportConfig(column_map=mapping, units={"current": "mA"}))
    assert exc.value.finding.column == "Response/µA"


def test_mapped_voltage_suffix_retains_reference_and_rejects_an_invalid_current_prefix(tmp_path):
    source = tmp_path / "mapped.csv"
    mapping = {"potential": "Bias/mV vs Ag/AgCl", "current": "Signal (MA)"}
    config = ImportConfig(column_map=mapping, units={"current": "mA"})
    source.write_text("Bias/mV vs Ag/AgCl,Signal (MA)\n100,2\n200,3\n", encoding="utf-8")
    with pytest.raises(TraceError, match="UNSUPPORTED_UNIT") as exc:
        read_trace(source, config)
    assert exc.value.finding.column == "Signal (MA)"

    source.write_text("Bias/mV vs Ag/AgCl,Signal (filtered)\n100,2\n200,3\n", encoding="utf-8")
    config = ImportConfig(column_map={**mapping, "current": "Signal (filtered)"}, units={"current": "mA"})
    result = read_trace(source, config)
    np.testing.assert_allclose(result.potential_v, [.1, .2])
    assert result.metadata.reference_electrode == "Ag/AgCl"


@pytest.mark.parametrize("header", ["E/MV,I/mA", "E/V,I/MA", "E/V,I/mA,t/MS"])
def test_unsupported_capital_prefix_is_not_treated_as_milli(tmp_path, header):
    source = tmp_path / "prefix.csv"
    source.write_text(f"{header}\n0.2,5,0\n", encoding="utf-8")
    with pytest.raises(TraceError, match="UNSUPPORTED_UNIT"):
        read_trace(source)


def test_bom_and_reference_annotations_preserve_units_and_coordinate_scale(tmp_path):
    source = tmp_path / "axis.csv"
    source.write_text("Potential (mV vs Li/Li+),<I>/µA,Commanded potential (V vs. Li/Li+)\n"
                      "800,-2,0.799\n810,3,0.809\n", encoding="utf-8-sig")
    config = ImportConfig(encoding="utf-8")
    trace = read_trace(source, config)
    assert trace.metadata.reference_electrode == "Li/Li+"
    assert trace.source.headers[0] == "Potential (mV vs Li/Li+)"
    np.testing.assert_allclose(trace.potential_v, [.8, .81])
    np.testing.assert_allclose(trace.programmed_potential_v, [.799, .809])
    supplied = TraceMetadata(reference_electrode="li/li+")
    assert read_trace(source, config, metadata=supplied).metadata == supplied
    with pytest.raises(TraceError, match="REFERENCE_CONFLICT"):
        read_trace(source, config, metadata=TraceMetadata(reference_electrode="LTO"))
    source.write_text("E/V vs Li/Li+,I/A,Commanded potential (V vs LTO)\n0.8,-0.002,0.799\n", encoding="utf-8")
    with pytest.raises(TraceError, match="REFERENCE_CONFLICT") as exc:
        read_trace(source)
    assert exc.value.finding.column == "Commanded potential (V vs LTO)"


def test_multiword_whitespace_header_has_one_column_per_measurement(tmp_path):
    source = tmp_path / "instrument.txt"
    source.write_text("Elapsed time (ms) Working electrode potential (mV vs Li/Li+) Working electrode current (µA)\n"
                      "0 800 2\n1 801 3\n", encoding="utf-8")
    trace = read_trace(source)
    assert trace.source.delimiter == "whitespace"
    assert trace.metadata.reference_electrode == "Li/Li+"
    np.testing.assert_allclose(trace.current_a, [2e-6, 3e-6])
    np.testing.assert_equal(trace.source_rows, [2, 3])


def test_current_label_with_density_unit_and_whitespace_annotation(tmp_path):
    source = tmp_path / "density.txt"
    source.write_text("Potential (V)  Current (mA cm⁻²)\n0.1 1\n0.2 2\n", encoding="utf8")
    result = read_trace(source)
    assert result.current_a is None
    np.testing.assert_equal(result.current_density_ma_cm2, [1, 2])


def test_compact_autolab_header_and_case_sensitive_si_prefixes(tmp_path):
    source = tmp_path / "compact.csv"
    source.write_text(
        "Elapsed time (ms),Ewe/mV,<I>/µA,Scan rate (mV s⁻¹),Electrode area [mm²]\n"
        "0,800,2.96,100,37\n1,801,3.00,100,37\n", encoding="utf-8",
    )
    trace = read_trace(source)
    np.testing.assert_allclose(trace.potential_v, [.8, .801])
    np.testing.assert_allclose(trace.current_a, [2.96e-6, 3e-6])
    np.testing.assert_allclose(trace.time_s, [0, .001])
    assert trace.source.conversions[1].original_unit == "µA"
    assert trace.source.conversions[0].field == "potential"

    source.write_text("E/V,I/MA\n1,2\n2,3\n", encoding="utf-8")
    bad_prefix = ImportConfig(delimiter=",", column_map={"potential": "E/V", "current": "I/MA"},
                              units={"potential": "V", "current": "MA"})
    with pytest.raises(TraceError, match="UNSUPPORTED_UNIT"):
        read_trace(source, bad_prefix)


def test_mapped_vendor_header_qualifier_is_distinct_from_a_unit(tmp_path):
    source = tmp_path / "scan.csv"
    source.write_text("E (mV),Channel 3 (filtered)\n100,-2\n200,5\n", encoding="utf-8")
    config = ImportConfig(column_map={"current": "Channel 3 (filtered)"}, units={"current": "uA"})
    trace = read_trace(source, config)
    np.testing.assert_allclose(trace.current_a, [-2e-6, 5e-6])
    source.write_text("E (mV),Channel 3 (mA)\n100,-2\n200,5\n", encoding="utf-8")
    config = ImportConfig(column_map={"current": "Channel 3 (mA)"}, units={"current": "uA"})
    with pytest.raises(TraceError, match="UNIT_CONFLICT"):
        read_trace(source, config)


def test_mapped_vendor_path_preserves_a_nonunit_suffix_and_validates_electrical_units(tmp_path):
    source = tmp_path / "scan.csv"
    for header, error in (("CH2/Filtered", None), ("CH2/mA", "UNIT_CONFLICT"), ("CH2/kA", "UNSUPPORTED_UNIT")):
        source.write_text(f"E (mV),{header}\n100,-2\n200,5\n", encoding="utf-8")
        config = ImportConfig(column_map={"current": header}, units={"current": "uA"})
        if error:
            with pytest.raises(TraceError, match=error):
                read_trace(source, config)
        else:
            trace = read_trace(source, config)
            np.testing.assert_allclose(trace.current_a, [-2e-6, 5e-6])
            assert trace.source.conversions[1].source_column == header


def test_xlsx_with_stale_dimensions_keeps_sparse_values_and_original_rows(tmp_path):
    normal, stale = tmp_path / "normal.xlsx", tmp_path / "stale.xlsx"
    book = Workbook()
    book.active.append(("E_V", "I_mA", "time_s"))
    book.active.append((.1, -.002, .02))
    book.active.append(())
    book.active.append((.2, .003))
    book.save(normal)
    book.close()

    with ZipFile(normal) as source, ZipFile(stale, mode="w") as altered:
        for member in source.infolist():
            payload = source.read(member)
            if member.filename == "xl/worksheets/sheet1.xml":
                payload, replaced = re.subn(br'<dimension ref="[^"]+"', b'<dimension ref="A1"', payload, count=1)
                assert replaced == 1
            altered.writestr(member, payload)

    trace = read_trace(stale)
    np.testing.assert_array_equal(trace.source_rows, [2, 4])
    np.testing.assert_allclose(trace.current_a, [-2e-6, 3e-6])
    np.testing.assert_equal(trace.time_s, [.02, np.nan])
    assert trace.source.raw_rows[-1] == (.2, .003, None)
    assert trace.qc_flags[0].source_row == 4


def test_xlsx_with_chart_sheet_uses_the_only_measurement_sheet(tmp_path):
    source = tmp_path / "scan.xlsx"
    with_data = Workbook()
    sheet = with_data.active
    sheet.title = "Scan"
    sheet.append(("E_V", "I_mA"))
    sheet.append((.1, .001))
    sheet.append((.2, .002))
    chart = LineChart()
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    with_data.create_chartsheet("Preview").add_chart(chart)
    with_data.save(source)
    with_data.close()
    assert read_trace(source).source.sheet_name == "Scan"
    with pytest.raises(TraceError, match="WORKSHEET_NOT_FOUND"):
        read_trace(source, ImportConfig(sheet_name="Preview"))


def test_xlsx_requires_selection_and_preserves_workbook(tmp_path):
    source = tmp_path / "input.xlsx"
    workbook = Workbook()
    workbook.active.title = "Notes"
    sheet = workbook.create_sheet("Trial")
    sheet.append(("Potential [V]", "Current (mA)", "t (min)"))
    sheet.append((0.1, -0.2, 0.1))
    sheet.append((0.2, 0.3, 0.2))
    workbook.save(source)
    original = source.read_bytes()
    with pytest.raises(TraceError) as error:
        read_trace(source)
    assert error.value.finding.code == "WORKSHEET_REQUIRED"
    trace = read_trace(source, ImportConfig(sheet_name="Trial"))
    assert trace.source.sheet_name == "Trial"
    np.testing.assert_allclose(trace.current_ma, [-0.2, 0.3])
    np.testing.assert_allclose(trace.time_s, [6.0, 12.0])
    assert original == source.read_bytes()


def test_invalid_cells_have_original_locations_and_serialize_as_null(tmp_path):
    source = tmp_path / "scan.csv"
    source.write_bytes(b"E_V,I_mA\n0.1,NA\n\n0.2,inf\n0.3,bad\n0.4,-1\n")
    trace = read_trace(source, synthetic=True)
    assert trace.source.synthetic
    assert [flag.code for flag in trace.qc_flags] == ["MISSING_VALUE", "NONFINITE_NUMBER", "INVALID_NUMBER"]
    assert [flag.source_row for flag in trace.qc_flags] == [2, 4, 5]
    assert trace.source.raw_rows[1] == ("0.2", "inf")
    serialized = json.loads(to_json(trace))
    assert serialized["current_a"] == [None, None, None, -0.001]


@pytest.mark.parametrize(
    ("content", "config", "code", "row"),
    [
        (b"E,I\n0.1,1\n", ImportConfig(), "UNIT_REQUIRED", 1),
        (b"E_V,I_mA\n0.1,1\n", ImportConfig(units={"potential": "mV"}), "UNIT_CONFLICT", 1),
        (b"E_V,I_mA,current_A\n0.1,1,2\n", ImportConfig(), "AMBIGUOUS_COLUMN", 1),
        (b"E_V,I_mA\n0.1,1,2\n", ImportConfig(), "ROW_WIDTH_MISMATCH", 2),
        (b'E_V,I_mA\n0.1,"1\n', ImportConfig(), "INVALID_DELIMITED_ROW", 2),
    ],
)
def test_import_raises_structured_contract_errors(tmp_path, content, config, code, row):
    source = tmp_path / "scan.csv"
    source.write_bytes(content)
    with pytest.raises(TraceError) as error:
        read_trace(source, config)
    assert (error.value.finding.code, error.value.finding.source_row) == (code, row)


def test_source_snapshot_is_immutable():
    original = np.array([0.0, 1.0])
    result = TraceData.from_measurements(potential_v=original, current_ma=[-1, 2])
    original[:] = [-5, -6]
    np.testing.assert_array_equal(result.potential_v, [0, 1])
    with pytest.raises(ValueError):
        result.potential_v.setflags(write=True)
    with pytest.raises(ValueError, match="same length"):
        TraceData.from_measurements(potential_v=[0, 1], current_ma=[2])
    with pytest.raises(ValueError, match="area_cm2"):
        TraceMetadata(electrode_area_cm2=-1)


def test_cv_inputs_keep_conditions_and_concentration():
    trace = TraceData.from_measurements(
        potential_v=[0, 1], current_ma=[-1, 2], metadata=TraceMetadata(reference_electrode="Li/Li+"),
    )
    cv_trace = CVTrace(trace_id="r1", trace=trace, fc_concentration_mm=0.5)
    input_data = CVInput(sample_id="S1", formulation_id="A", traces=[cv_trace])
    assert input_data.traces == (cv_trace,)
    assert json.loads(to_json(input_data))["traces"][0]["fc_concentration_mm"] == 0.5


def test_yaml_controls_and_defaults(tmp_path):
    bundled = Path(__file__).resolve().parents[2] / "configs" / "common.yaml"
    assert load_common_config(bundled) == CommonConfig()
    override = tmp_path / "override.yaml"
    override.write_text("ir:\n  high_ir_drop_v: 0.2\nsignal:\n  sg_window_v: 0.03\n", encoding="utf8")
    loaded = load_common_config(override)
    assert loaded.ir.high_ir_drop_v == 0.2
    assert loaded.signal.sg_window_v == 0.03
    override.write_text("signal:\n  sg_window_V: 0.03\n", encoding="utf8")
    with pytest.raises(ValueError, match="Unknown signal options"):
        load_common_config(override)
    override.write_text("scan:\n  maximum_missing_points: -1\n", encoding="utf8")
    with pytest.raises(ValueError, match="maximum_missing_points"):
        load_common_config(override)


def test_duplicate_yaml_parameters_fail_and_explicit_merge_override_works(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("ir:\n  high_ir_drop_v: 0.2\n  high_ir_drop_v: 0.3\n", encoding="utf-8")
    with pytest.raises(ConstructorError, match="duplicate key 'high_ir_drop_v'"):
        load_common_config(path)
    path.write_text("ir:\n  <<: {high_ir_drop_v: 0.2}\n  high_ir_drop_v: 0.3\n", encoding="utf-8")
    assert load_common_config(path).ir.high_ir_drop_v == 0.3


@pytest.mark.parametrize("values", [{"scan_rate_v_s": True}, {"r_u_ohm": False}, {"cycle_index": 1.5}])
def test_metadata_rejects_mistyped_physical_values(values):
    with pytest.raises(ValueError, match=next(iter(values))):
        TraceMetadata(**values)
