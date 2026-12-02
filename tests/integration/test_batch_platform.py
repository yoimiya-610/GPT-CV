import csv
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
from openpyxl import load_workbook

from electrochem import (
    ExperimentConstraints, analyze_esw_batch, analyze_fc_batch, analyze_fc_peaks, recommend_next_experiment,
)
from electrochem.batch import run_record
from electrochem.cli import main
from electrochem.core import LSVInput, TraceData, TraceMetadata, to_json
from electrochem.esw import ESWConfig, QualityGrade, analyze_esw, analyze_esw_window
from electrochem.esw.comparison import combine_window
from electrochem.simulation import generate_esw_case, generate_fc_case
from electrochem.simulation.datasets import export_case, write_trace_csv
from electrochem.reporting import summary_row


def _entry(case, base):
    manifest = export_case(case, base)
    return json.loads(manifest.read_text(encoding="utf-8"))["analysis_input"]


def _window_scan(x, current, *, sign, origin):
    metadata = TraceMetadata(reference_electrode="Synthetic RE", electrode_material="Pt", electrode_area_cm2=1.0,
                             scan_rate_v_s=.05, r_u_ohm=0.0, ir_compensation_status="none",
                             sample_state="matched", temperature_k=298.15)
    trace = TraceData.from_measurements(potential_v=origin + sign * x, current_ma=sign * current,
                                        time_s=x / .05, metadata=metadata)
    return LSVInput(sample_id="window", formulation_id="formulation",
                    direction="anodic" if sign > 0 else "cathodic", trace=trace)


def test_python_batch_keeps_order_window_and_in_memory_provenance():
    anodic = generate_esw_case("esw_clean_anodic").data
    cathodic = generate_esw_case("esw_clean_cathodic").data
    mismatched = analyze_esw_batch([(anodic, cathodic)])[0]
    assert not mismatched.result.conditions.comparable
    assert mismatched.recommendation.action == "MATCH_WINDOW_CONDITIONS"
    cathodic = replace(cathodic, formulation_id=anodic.formulation_id)
    records = analyze_esw_batch([anodic, (cathodic, anodic), (anodic, cathodic)])
    assert [row.outcome for row in records] == ["completed", "failed", "completed"]
    assert records[0].result.onset_potential_v == analyze_esw(anodic).onset_potential_v
    assert records[1].failure.stage == "analysis"
    assert records[2].result.conditions.comparable
    assert records[2].result.sustained.width_v > 0
    assert [source.role for source in records[2].sources] == ["anodic", "cathodic"]
    assert len(records[0].sources[0].normalized_trace_sha256) == 64
    assert records[0].sources[0].normalized_trace_sha256 == records[2].sources[0].normalized_trace_sha256
    assert json.loads(to_json(records[2]))["analysis_time_utc"].endswith("+00:00")


def test_python_fc_batch_preserves_quality_withheld_and_control_sources():
    no_fc = generate_fc_case("fc_absent_reversible_interference").data
    ideal = generate_fc_case("fc_ideal").data
    first, second = analyze_fc_batch([no_fc, ideal])
    assert first.outcome == second.outcome == "completed"
    assert first.result.e_half_v is None
    assert second.result.e_half_v == analyze_fc_peaks(ideal).e_half_v
    assert second.recommendation.action == "COMPLETE"
    assert second.recommendation.requires_manual_approval is False
    assert [source.role for source in second.sources] == ["traces.0", "blank_cv"]


def test_recommendations_require_same_reference_and_bounded_extension():
    data = generate_esw_case("esw_no_boundary").data
    result = analyze_esw(data)
    assert recommend_next_experiment(result).action == "REVIEW_SWEEP_LIMITS"
    wrong_scale = ExperimentConstraints(maximum_potential_v=4.7, reference_electrode="Other RE")
    assert "permitted_sweep_limit_v" not in recommend_next_experiment(result, wrong_scale).suggested_parameters
    constraints = ExperimentConstraints(maximum_potential_v=4.7, reference_electrode=data.trace.metadata.reference_electrode)
    suggestion = recommend_next_experiment(result, constraints)
    assert suggestion.action == "EXTEND_ESW_SWEEP"
    assert suggestion.suggested_parameters["permitted_sweep_limit_v"] == 4.7
    assert suggestion.requires_manual_approval
    too_short = replace(constraints, maximum_potential_v=result.censored_limit_v)
    assert recommend_next_experiment(result, too_short).action == "REVIEW_SWEEP_LIMITS"
    adjusted_trace = replace(data.trace, programmed_potential_v=data.trace.potential_v + 1)
    prepared = replace(result.diagnostics.prepared, trace=adjusted_trace)
    adjusted_result = replace(result, diagnostics=replace(result.diagnostics, prepared=prepared))
    assert recommend_next_experiment(adjusted_result, constraints).action == "REVIEW_SWEEP_LIMITS"
    with pytest.raises(ValueError, match="reference electrode"):
        ExperimentConstraints(maximum_potential_v=4.7)


def test_recommendations_gate_the_configured_fc_dose():
    data = generate_fc_case("fc_ambiguous_pairs").data
    result = analyze_fc_peaks(data)
    assert recommend_next_experiment(result).action == "ADDITIONAL_CONCENTRATION_CV"
    assert not recommend_next_experiment(result, ExperimentConstraints(maximum_fc_concentration_mm=.25)).suggested_parameters
    suggestion = recommend_next_experiment(result, ExperimentConstraints(maximum_fc_concentration_mm=.75))
    assert suggestion.suggested_parameters["fc_concentration_mm"] == .5
    missing = generate_fc_case("fc_without_identity_controls").data
    assert recommend_next_experiment(analyze_fc_peaks(missing)).action == "MATCHED_BLANK_CV"


def test_dataset_cli_exports_mixed_samples_and_isolates_a_failed_file(tmp_path, capsys):
    first = _entry(generate_esw_case("esw_clean_anodic"), tmp_path)
    second = {"sample_id": "broken", "method": "esw", "direction": "anodic", "trace": "not-found.csv"}
    third = _entry(generate_fc_case("fc_ideal"), tmp_path)
    first["sample_id"] = "=1+1"
    manifest = tmp_path / "dataset.yaml"
    manifest.write_text(to_json({"schema_version": 1, "samples": [first, second, third]}), encoding="utf-8")
    config = tmp_path / "esw.yaml"
    config.write_text("noise_multiplier: 5.5\n", encoding="utf-8")
    args = ["dataset", str(manifest), "--output-dir", str(tmp_path / "runs"), "--esw-config", str(config),
            "--format", "json", "--format", "csv", "--format", "xlsx", "--plot-format", "svg", "--dpi", "70"]
    assert main(args) == 1
    root = tmp_path / "runs"
    batch_dir, = root.iterdir()
    assert str(batch_dir) in capsys.readouterr().out
    batch = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))
    assert batch["totals"] == {"samples": 3, "completed": 2, "failed": 1, "samples_with_artifact_failures": 0}
    assert batch["samples"][2]["fc_e_half_v"] is not None
    samples = [json.loads((batch_dir / row["report_path"]).read_text(encoding="utf-8")) for row in batch["samples"]]
    esw, broken, fc = (sample["analysis"] for sample in samples)
    assert samples[0]["data_origin"] == samples[2]["data_origin"] == "synthetic"
    assert esw["config"]["noise_multiplier"] == 5.5
    source = esw["sources"][0]
    assert source["sha256"] == hashlib.sha256((tmp_path / first["trace"]["path"]).read_bytes()).hexdigest()
    assert source["metadata"]["reference_electrode"] == "Synthetic RE"
    assert source["units"]["current_density_ma_cm2"] == "mA/cm²"
    assert broken["failure"]["finding"]["code"] == "FILE_READ_FAILED"
    assert broken["sources"][0]["path"].endswith("not-found.csv")
    assert fc["result"]["score_breakdown"]["identity"]["items"]
    assert fc["recommendation"]["action"] == "COMPLETE"
    for sample in (samples[0], samples[2]):
        diagnostic, = sample["diagnostics"]
        assert "Synthetic Data" in (batch_dir / diagnostic).read_text(encoding="utf-8")
    with (batch_dir / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["sample_id"] == "'=1+1"
    assert rows[1]["failure_code"] == "FILE_READ_FAILED"
    with (batch_dir / "analysis.log").open(encoding="utf-8") as stream:
        log = [json.loads(line) for line in stream]
    assert [line["event"] for line in log] == ["batch_started", *["sample_finished"] * 3, "batch_finished"]
    workbook = load_workbook(batch_dir / "summary.xlsx")
    try:
        assert workbook.sheetnames == ["Samples", "Sources"]
        assert workbook["Samples"]["B2"].value == "=1+1"
        assert workbook["Samples"]["B2"].data_type == "s"
        assert workbook["Sources"].max_row == 5
        headers = [cell.value for cell in workbook["Samples"][1]]
        assert workbook["Samples"].cell(4, headers.index("fc_e_half_v") + 1).data_type == "n"
    finally:
        workbook.close()


def test_single_and_multifile_cli_and_format_selection(tmp_path):
    first = _entry(generate_esw_case("esw_clean_anodic"), tmp_path)
    second = _entry(generate_esw_case("esw_plateau"), tmp_path)
    files = [str(tmp_path / entry["trace"]["path"]) for entry in (first, second)]
    metadata = tmp_path / "metadata.yaml"
    metadata.write_text(to_json(first["trace"]["metadata"]), encoding="utf-8")
    root = tmp_path / "runs"
    shared = ["--direction", "anodic", "--metadata", str(metadata), "--output-dir", str(root), "--synthetic-data"]
    assert main(["esw", files[0], "--format", "json", *shared]) == 0
    single, = root.iterdir()
    assert (single / "batch.json").is_file() and not (single / "summary.csv").exists()
    assert main(["esw", *files, "--format", "csv", *shared]) == 0
    multi, = (path for path in root.iterdir() if path != single)
    assert (multi / "summary.csv").is_file() and not (multi / "batch.json").exists()
    assert len(list((multi / "reports").glob("*.json"))) == 2


def test_dataset_cli_accepts_an_esw_window_and_renders_both_directions(tmp_path):
    anodic = _entry(generate_esw_case("esw_clean_anodic"), tmp_path)
    cathodic = _entry(generate_esw_case("esw_clean_cathodic"), tmp_path)
    entry = {"method": "esw-window", "sample_id": "matched", "synthetic": True,
             "anodic": {"trace": anodic["trace"]}, "cathodic": {"trace": cathodic["trace"]}}
    manifest = tmp_path / "dataset.json"
    manifest.write_text(to_json({"schema_version": 1, "samples": [entry]}), encoding="utf-8")
    output = tmp_path / "runs"
    assert main(["dataset", str(manifest), "--output-dir", str(output), "--plot-format", "pdf"]) == 0
    run, = output.iterdir()
    summary = json.loads((run / "batch.json").read_text(encoding="utf-8"))["samples"][0]
    assert summary["analysis_status"] == "WINDOW_MEASURED"
    assert summary["esw_sustained_width_v"] > 0
    for direction in ("anodic", "cathodic"):
        assert (run / "diagnostics" / f"0001-{direction}.pdf").read_bytes().startswith(b"%PDF-")


def test_fc_cli_keeps_blank_and_spike_metadata_independent(tmp_path):
    entry = _entry(generate_fc_case("fc_ideal"), tmp_path)
    spike, = entry["traces"]
    blank = entry["blank_cv"]
    spike_metadata = tmp_path / "spike.yaml"
    blank_metadata = tmp_path / "blank.yaml"
    spike_metadata.write_text(to_json(spike["trace"]["metadata"]), encoding="utf-8")
    blank_metadata.write_text(to_json(blank["trace"]["metadata"]), encoding="utf-8")
    output = tmp_path / "runs"
    args = ["fc", str(tmp_path / spike["trace"]["path"]), "--blank", str(tmp_path / blank["trace"]["path"]),
            "--metadata", str(spike_metadata), "--synthetic-data", "--output-dir", str(output),
            "--concentration-mm", "1", "--solvent-id", spike["solvent_id"], "--dilution-fraction", "0.005",
            "--reference-drift-bound-v", "0.001"]
    assert main(args) == 0
    partial, = output.iterdir()
    report = json.loads((partial / "reports" / "0001.json").read_text(encoding="utf-8"))["analysis"]
    assert report["sources"][0]["metadata"]["reference_electrode"] == "Synthetic RE"
    assert report["sources"][1]["metadata"]["reference_electrode"] is None
    assert report["result"]["e_half_v"] is None
    assert main([*args, "--blank-metadata", str(blank_metadata)]) == 0
    matched, = (path for path in output.iterdir() if path != partial)
    report = json.loads((matched / "reports" / "0001.json").read_text(encoding="utf-8"))["analysis"]
    assert report["sources"][1]["metadata"]["reference_electrode"] == "Synthetic RE"
    assert report["result"]["e_half_v"] is not None


def test_dataset_import_overrides_merge_column_maps_and_units(tmp_path):
    source = tmp_path / "instrument.csv"
    source.write_text(
        "Timestamp,Voltage,Signal\n" + "".join(
            f"{index * .5:.1f},{3000 + index},{max(0, index - 600) * 4}\n"
            for index in range(1201)
        ), encoding="utf-8",
    )
    neighbor = tmp_path / "original-clock.csv"
    neighbor.write_text(
        "Clock,Voltage,Signal\n" + "".join(
            f"{index * 500},{3000 + index},{max(0, index - 600) * 4}\n"
            for index in range(1201)
        ), encoding="utf-8",
    )
    common = tmp_path / "common.yaml"
    common.write_text(
        "import_config:\n"
        "  column_map: {potential: Voltage, current: Signal, time: Clock}\n"
        "  units: {potential: mV, current: uA, time: ms}\n", encoding="utf-8",
    )
    sample = {
        "method": "esw", "direction": "anodic", "synthetic": True,
        "metadata": {"reference_electrode": "Synthetic RE", "electrode_material": "Pt",
                     "electrode_area_cm2": 1, "r_u_ohm": 0, "ir_compensation_status": "none"},
    }
    manifest = tmp_path / "dataset.yaml"
    manifest.write_text(to_json({
        "schema_version": 1,
        "samples": [{
            **sample, "sample_id": "override",
            "trace": {"path": source.name, "import_config": {
                "column_map": {"time": "Timestamp"}, "units": {"time": "s"},
            }},
        }, {**sample, "sample_id": "original", "trace": neighbor.name}],
    }), encoding="utf-8")
    output = tmp_path / "runs"
    assert main(["dataset", str(manifest), "--common-config", str(common), "--output-dir", str(output)]) == 0
    batch_dir, = output.iterdir()
    batch = json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))
    for row, (time_column, time_unit) in zip(batch["samples"], (("Timestamp", "s"), ("Clock", "ms")), strict=True):
        assert row["outcome"] == "completed"
        assert row["analysis_status"] == "BOUNDARY_OBSERVED"
        assert row["esw_sustained_onset_v"] == pytest.approx(3.625)
        report = json.loads((batch_dir / row["report_path"]).read_text(encoding="utf-8"))["analysis"]
        config = report["sources"][0]["import_config"]
        assert config["column_map"] == {"potential": "Voltage", "current": "Signal", "time": time_column}
        assert config["units"] == {"potential": "mV", "current": "uA", "time": time_unit}
        assert {item["field"] for item in report["sources"][0]["conversions"]} == {"potential", "current", "time"}


def test_window_qualifies_quality_roundoff_and_reports_both_censor_bounds(tmp_path):
    x = np.linspace(0, 1.2, 1201)
    ramp = 4 * np.maximum(x - .60, 0)
    anodic = _window_scan(x, ramp, sign=1, origin=3.0)
    inverted_cathodic = _window_scan(x, ramp, sign=-1, origin=4.4)
    touching_cathodic = _window_scan(x, ramp, sign=-1, origin=4.25)
    inverted = run_record(1, "esw-window", (anodic, inverted_cathodic), ESWConfig())
    assert inverted.result.sustained.width_v is None
    assert "WINDOW_SUSTAINED_BOUNDARIES_INVERTED" in {flag.code for flag in inverted.result.qc_flags}
    assert inverted.recommendation.action == "REVIEW_WINDOW_BOUNDARIES"
    assert summary_row(inverted, None, [], [])["analysis_status"] == "WINDOW_UNRESOLVED"

    touching = run_record(2, "esw-window", (anodic, touching_cathodic), ESWConfig())
    assert touching.result.sustained.width_v is None
    assert "WINDOW_SUSTAINED_BOUNDARIES_INVERTED" in {flag.code for flag in touching.result.qc_flags}

    boundary_a, boundary_c = analyze_esw(anodic), analyze_esw(_window_scan(x, ramp, sign=-1, origin=3.0))
    failed_quality = combine_window(replace(boundary_a, quality_grade=QualityGrade.FAIL), boundary_c)
    assert failed_quality.sustained.width_v is None
    assert "WINDOW_SUSTAINED_QUALITY_FAILED" in {flag.code for flag in failed_quality.qc_flags}

    censored_cathodic = _window_scan(x, np.zeros_like(x), sign=-1, origin=3.0)
    censored = run_record(4, "esw-window", (anodic, censored_cathodic), ESWConfig())
    row = summary_row(censored, None, [], [])
    assert censored.result.first.lower_bound_v is not None
    assert censored.result.sustained.lower_bound_v is not None
    assert row["esw_first_lower_bound_v"] == censored.result.first.lower_bound_v
    assert row["esw_first_lower_bound_inclusive"] is False
    assert row["esw_sustained_lower_bound_v"] == censored.result.sustained.lower_bound_v
    assert row["esw_sustained_lower_bound_inclusive"] is False

    entry = {"method": "esw-window", "sample_id": "bounded", "synthetic": True, "metadata": anodic.trace.metadata}
    for direction, scan in (("anodic", anodic), ("cathodic", censored_cathodic)):
        path = tmp_path / f"{direction}.csv"
        write_trace_csv(path, scan.trace)
        entry[direction] = {"trace": path.name}
    manifest = tmp_path / "dataset.json"
    manifest.write_text(to_json({"schema_version": 1, "samples": [entry]}), encoding="utf-8")
    output = tmp_path / "runs"
    assert main(["dataset", str(manifest), "--output-dir", str(output),
                 "--format", "json", "--format", "csv", "--format", "xlsx"]) == 0
    run, = output.iterdir()
    summary, = json.loads((run / "batch.json").read_text(encoding="utf-8"))["samples"]
    with (run / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_summary, = csv.DictReader(stream)
    book = load_workbook(run / "summary.xlsx", read_only=True)
    try:
        headers, values = book["Samples"].values
        xlsx_summary = dict(zip(headers, values))
    finally:
        book.close()
    assert summary["analysis_status"] == "WINDOW_LOWER_BOUND"
    sample_report = json.loads((run / summary["report_path"]).read_text(encoding="utf-8"))["analysis"]["result"]
    for window in ("first", "sustained"):
        bound = f"esw_{window}_lower_bound_v"
        inclusive = f"esw_{window}_lower_bound_inclusive"
        expected = getattr(censored.result, window).lower_bound_v
        assert summary[bound] == pytest.approx(expected)
        assert float(csv_summary[bound]) == pytest.approx(expected)
        assert xlsx_summary[bound] == pytest.approx(expected)
        assert sample_report[window]["lower_bound_v"] == pytest.approx(expected)
        assert summary[inclusive] is xlsx_summary[inclusive] is sample_report[window]["lower_bound_inclusive"] is False
        assert csv_summary[inclusive] == "False"
