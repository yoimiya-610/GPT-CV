"""Compare both public ESW APIs on Gemini-CV's synthetic fixtures and known signals."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml


def domain_api(gpt_root, gemini_root):
    sys.path[:0] = [str(gpt_root / "src"), str(gemini_root / "src")]
    from electrochem import core, esw
    from echem_screening import aesw, io
    return core, esw, aesw, io


def gpt_config(esw, gemini):
    threshold = gemini.threshold
    common = esw.ESWConfig().common
    return esw.ESWConfig(
        common=replace(common, signal=replace(common.signal, sg_window_v=gemini.preprocess.smoothing_width_v,
                                              sg_polyorder=gemini.preprocess.smoothing_polyorder)),
        noise_multiplier=threshold.noise_multiplier,
        minimum_event_width_v=threshold.min_width_v,
        minimum_sustained_width_v=gemini.events.sustained_tail_width_v,
        preferred_tail_width_v=gemini.events.sustained_tail_width_v,
        absolute_threshold_ma_cm2=threshold.density_threshold_ma_cm2,
        absolute_threshold_ma=(1000 * threshold.current_threshold_a if threshold.current_threshold_a else .10),
        sensitivity_thresholds_ma_cm2=threshold.sensitivity_density_ma_cm2,
        sensitivity_thresholds_ma=tuple(1000 * value for value in threshold.sensitivity_current_a),
    )


def native_import(api, path, parsed):
    core, _, _, _ = api
    # Text files in this fixture set are UTF-8 with BOM or UTF-16 with BOM.
    encoding = "utf-16" if path.suffix == ".txt" else "utf-8-sig"
    try:
        result = core.read_trace(path, core.ImportConfig(encoding=encoding), synthetic=True)
    except core.TraceError as error:
        return {"status": error.finding.code}
    kind = "total-current" if result.current_a is not None else "current-density"
    output = {"status": kind, "rows": int(result.potential_v.size),
              "invalid_rows": sorted({flag.source_row for flag in result.qc_flags if flag.source_row is not None})}
    if parsed is not None and result.current_a is not None:
        rows = np.searchsorted(result.source_rows, parsed.report.source_rows)
        output["shared_rows_equal"] = bool(
            np.all(rows < result.source_rows.size)
            and np.array_equal(result.source_rows[rows], parsed.report.source_rows)
            and all(np.allclose(left[rows], right, rtol=1e-12, atol=1e-14) for left, right in (
                (result.potential_v, parsed.data.potential_v), (result.current_a, parsed.data.current_a),
                (result.time_s, parsed.data.time_s),
            ))
        )
    return output


def analyze_pair(api, data, config, *, name, rows=None):
    core, esw, aesw, _ = api
    gemini = aesw.analyze_esw(data, config)
    cycle = next((cycle for cycle in gemini.cycles if cycle.cycle == gemini.report_cycle), None)
    if cycle is None:
        return {"gemini_status": gemini.status.value, "branches": []}
    metadata = gemini.metadata
    options = gpt_config(esw, config)

    def gpt_input(raw):
        return core.LSVInput(
            sample_id=name, formulation_id="synthetic", direction="anodic" if raw.direction.sign > 0 else "cathodic",
            ocp_v=metadata.ocp_v, trace=core.TraceData(
                potential_v=raw.potential_v, current_a=raw.current_a, time_s=raw.time_s,
                source_rows=rows[raw.raw_indices] if rows is not None else raw.raw_indices + 1,
                source=core.SourceInfo(synthetic=True), metadata=core.TraceMetadata(
                    electrode_area_cm2=None if config.mode.value == "current" else metadata.electrode_area_cm2,
                    scan_rate_v_s=metadata.scan_rate_v_s, reference_electrode=metadata.reference_electrode,
                    electrode_material="synthetic", sample_state="synthetic", r_u_ohm=0., ir_compensation_status="none",
                ),
            ),
        )

    inputs = {}
    results = []
    for branch in cycle.branches:
        inp = gpt_input(branch.raw)
        inputs[branch.raw.direction.sign] = inp
        later = next((item.raw for next_cycle in gemini.cycles if next_cycle.cycle > cycle.cycle for item in next_cycle.branches
                      if item.raw.direction is branch.raw.direction), None)
        if later is not None:
            inp = replace(inp, cycle2_data=gpt_input(later).trace)
        gpt = esw.analyze_esw(inp, options)
        limit = branch.sustained.limit
        comparison = gpt.cycle_comparison
        gemini_comparison = next((direction for check in gemini.cycle_comparisons
                                  if check.initial_cycle == cycle.cycle for direction in check.directions
                                  if direction.direction is branch.raw.direction), None)
        gemini_event = branch.events[-1] if branch.events else None
        gpt_charge = gpt.reaction_events[-1].charge if gpt.reaction_events else None
        results.append({
            "sign": branch.raw.direction.sign,
            "gemini_first_status": branch.first.status.value,
            "gemini_first_v": branch.first.potential_v,
            "gemini_sustained_status": branch.sustained.status.value,
            "gemini_sustained_v": branch.sustained.potential_v,
            "gemini_limit": [limit.operator, limit.potential_v] if limit else None,
            "gemini_events": [event.classification.value for event in branch.events],
            "gemini_peaks_v": [peak.potential_v for event in branch.events for peak in event.peaks if peak.potential_v is not None],
            "gemini_charge": gemini_event.charge if gemini_event else None,
            "gemini_charge_unit": gemini_event.charge_unit if gemini_event else None,
            "gemini_cycle2_charge_ratio": [peak.charge_magnitude_ratio for peak in gemini_comparison.peak_changes]
            if gemini_comparison else [],
            "gpt_status": gpt.status.value,
            "gpt_quality": gpt.quality_grade.value,
            "gpt_first_v": gpt.first_onset_potential_v,
            "gpt_sustained_v": gpt.onset_potential_v,
            "gpt_limit": [gpt.censoring_relation, gpt.censored_limit_v] if gpt.censored_limit_v is not None else None,
            "gpt_events": [event.reaction_class.value for event in gpt.reaction_events],
            "gpt_peaks_v": [peak.e_peak_v for peak in gpt.localized_reaction_peaks],
            "gpt_charge": gpt_charge.value if gpt_charge else None,
            "gpt_charge_unit": gpt_charge.unit if gpt_charge else None,
            "gpt_mode": gpt.current_mode.value if gpt.current_mode else None,
            "gpt_flags": sorted({flag.code for flag in gpt.qc_flags}),
            "gpt_cycle2_attenuation": [peak.charge_attenuation_fraction for peak in comparison.peak_comparisons] if comparison else [],
        })
    gpt_window = esw.analyze_esw_window(inputs[1], inputs[-1], options) if len(inputs) == len(results) == 2 else None
    result = {"gemini_status": gemini.status.value, "branches": results,
              "gemini_window_v": gemini.ESW_sustained, "gpt_window_v": gpt_window.esw_sustained_v if gpt_window else None}
    if len(gemini.cycles) > 1:
        raw = core.TraceData(potential_v=data.potential_v, current_a=data.current_a, time_s=data.time_s,
                             source_rows=rows, metadata=next(iter(inputs.values())).trace.metadata)
        prepared = core.prepare_trace(raw, options.common)
        result["gpt_complete_cycle_count"] = sum(cycle.complete for cycle in prepared.cycles)
        result["gpt_scan_directions"] = [branch.direction.sign for branch in prepared.branches]
    return result


def manifest_cases(api, root):
    _, _, aesw, io = api
    manifest = yaml.safe_load((root / "configs" / "manifest.yaml").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        path = root / case["file"]
        options = aesw.load_config(root / case["config"])
        entry = {"case": case["case"], "manifest_status": case["status"], "manifest_error": case["error"],
                 "truth_v": case["sustained_truth_v"], "peak_truth_v": case["peak_truth_v"],
                 "tolerance_v": case["tolerance_v"], "expected_dropped_rows": case["dropped_source_rows"],
                 "expected_events": case["report_first_branch_events"]}
        try:
            parsed = io.read_electrochem_file(path, options.input)
        except io.DataReadError as error:
            entry.update(gemini_error=error.code, gpt_import=native_import(api, path, None))
        else:
            entry.update(gemini_dropped_rows=list(parsed.report.dropped_source_rows), gpt_import=native_import(api, path, parsed))
            entry.update(analyze_pair(api, parsed.data, options, name=case["case"], rows=np.asarray(parsed.report.source_rows)))
        yield entry


def stress_cases(api):
    _, _, aesw, io = api
    x = np.linspace(0, 1.3, 1301)

    def wall(start=.76, slope=4.):
        return slope * np.maximum(x - start, 0)

    def peak(center, width, height):
        return height * np.exp(-.5 * ((x - center) / width)**2)

    cases = (
        ("linear_anodic", 1, wall(), 1.585),
        ("linear_cathodic", -1, wall(), .015),
        ("local_peak_and_wall", 1, peak(.38337, .024, .72) + wall(), 1.585),
        ("monotonic_shoulder", 1, wall(.69, 9.) + peak(.7967, .019, .22), None),
        ("periodic_plateau", 1, np.minimum(wall(.71, 7.), .85) * (1 + .12 * np.sin(143 * (x - .71))), None),
        ("short_rise", 1, wall(1.255, 10.), None),
        ("terminal_dropout", 1, np.minimum(wall(.71, 9.), .76) - peak(1.299, .003, 1.), None),
        ("short_bridged_precursor", 1, np.minimum(wall(.68, 10.), .78) - peak(.718, .004, 1.), None),
        ("censored_cathodic", -1, np.zeros_like(x), None),
        ("unsupported_spike", 1, peak(.50, .0002, 1.2), None),
    )
    for name, sign, signal, truth in cases:
        potential = .8 + sign * x
        current = .37 / 1000 * (.008 + .055 * (potential - .8) + sign * signal)
        data = io.ElectrochemData(x / .1, potential, current, metadata=io.ExperimentMetadata(.1, .37, "Li/Li+"))
        result = {"case": name, "truth_v": truth} | analyze_pair(api, data, aesw.AESWConfig(), name=name)
        if name.startswith("linear"):
            result["absolute_charge_truth_mc_cm2"] = 2 * ((1.3 - .76)**2 - (.1 / 4.)**2) / .1
        yield result


def verify(matrix):
    """Assert the shared numerical truths and the documented engine-specific refusal cases."""
    for entry in matrix["manifest"]:
        name = entry["case"]
        if entry["manifest_error"]:
            assert entry.get("gemini_error") == entry["manifest_error"], name
            # This fixture has a density column, which GPT-CV accepts as a separate channel.
            assert entry["gpt_import"]["status"] == "current-density", name
            continue
        assert entry["gemini_status"] == entry["manifest_status"], name
        assert entry["gpt_import"].get("shared_rows_equal"), name
        assert entry["gemini_dropped_rows"] == entry["expected_dropped_rows"], name
        assert entry["gpt_import"]["invalid_rows"] == entry["expected_dropped_rows"], name
        branch = entry["branches"][0]
        assert branch["gemini_events"] == entry["expected_events"], name
        if (truth := entry["truth_v"]) is not None:
            for engine in ("gemini", "gpt"):
                value = branch[f"{engine}_sustained_v"]
                assert value is not None and abs(value - truth) <= entry["tolerance_v"], (name, engine, value, truth)
                peaks = branch[f"{engine}_peaks_v"]
                assert len(peaks) == len(entry["peak_truth_v"]), (name, engine, peaks)
                assert all(abs(value - expected) <= entry["tolerance_v"]
                           for value, expected in zip(peaks, entry["peak_truth_v"])), (name, engine, peaks)

    files = {entry["case"]: entry for entry in matrix["manifest"]}
    cv = files["10_multi_cycle_decay"]
    assert cv["gpt_complete_cycle_count"] == 2 and cv["gpt_scan_directions"] == [1, -1, 1, -1]
    assert abs(cv["gemini_window_v"] - cv["gpt_window_v"]) < .001
    assert .58 < cv["branches"][0]["gpt_cycle2_attenuation"][0] < .65
    assert files["14_no_electrode_area"]["branches"][0]["gpt_mode"] == "mA"
    current_mode = files["14_current_mode"]["branches"][0]
    assert current_mode["gpt_charge_unit"] == "mC" and current_mode["gemini_charge_unit"] == "C"
    assert np.isclose(current_mode["gpt_charge"], 1000 * current_mode["gemini_charge"], rtol=1e-9, atol=1e-12)

    stress = {entry["case"]: entry["branches"][0] for entry in matrix["stress"]}
    for entry in matrix["stress"]:
        branch = stress[entry["case"]]
        if (truth := entry["truth_v"]) is not None:
            for engine in ("gemini", "gpt"):
                assert np.isclose(branch[f"{engine}_sustained_v"], truth, rtol=0, atol=.001)
        if (charge := entry.get("absolute_charge_truth_mc_cm2")) is not None:
            assert branch["gpt_charge_unit"] == branch["gemini_charge_unit"] == "mC/cm²"
            assert np.isclose(branch["gemini_charge"], branch["sign"] * charge)
            assert np.isclose(branch["gpt_charge"], charge)
    shoulder = stress["monotonic_shoulder"]
    assert shoulder["gemini_sustained_status"] == shoulder["gpt_quality"] == "REVIEW"
    assert shoulder["gemini_events"] == shoulder["gpt_events"] == ["OVERLAPPED"]
    plateau = stress["periodic_plateau"]
    assert plateau["gemini_sustained_status"] == plateau["gpt_quality"] == "PASS"
    assert plateau["gemini_events"] == plateau["gpt_events"] == ["SUSTAINED_REACTION"]
    for name in ("short_rise", "terminal_dropout"):
        assert stress[name]["gemini_sustained_v"] is stress[name]["gpt_sustained_v"] is None
        assert stress[name]["gemini_limit"] is stress[name]["gpt_limit"] is None
    assert stress["terminal_dropout"]["gemini_first_status"] == "PASS"
    assert stress["censored_cathodic"]["gemini_limit"] == stress["censored_cathodic"]["gpt_limit"] == ["<", -.5]
    assert stress["unsupported_spike"]["gpt_status"] == "REVIEW" and stress["unsupported_spike"]["gpt_limit"] is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini", required=True, type=Path, help="Gemini-CV checkout with the checked-in acquisition fixtures")
    parser.add_argument("--gpt", type=Path, default=Path(__file__).resolve().parents[1], help="GPT-CV checkout to import")
    parser.add_argument("--output", type=Path, help="Write JSON to a file instead of standard output")
    parser.add_argument("--check", action="store_true", help="Check the expected behavior of both patched repositories")
    args = parser.parse_args()
    api = domain_api(args.gpt.resolve(), args.gemini.resolve())
    output = {"dataset": "Synthetic Data", "manifest": list(manifest_cases(api, args.gemini / "examples" / "acceptance_data")),
              "stress": list(stress_cases(api))}
    text = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.check:
        verify(output)
        print(f"Verified {len(output['manifest'])} manifest runs and {len(output['stress'])} stress cases", file=sys.stderr)


if __name__ == "__main__":
    main()
