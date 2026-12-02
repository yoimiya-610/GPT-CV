"""Build the independent synthetic acceptance report, datasets, and figures."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy

from electrochem.core import to_json

from .benchmark import CaseFailure, CaseMeasurement, benchmark_payload, evaluate_cases, measure_case, summarize
from .datasets import export_case
from .esw_cases import ESW_SCENARIO_IDS, generate_esw_case
from .fc_cases import FC_SCENARIO_IDS, generate_fc_case
from .fixtures import ESWCase, FcCase
from .independent_cases import INDEPENDENT_ESW_IDS, INDEPENDENT_FC_IDS, independent_esw_case, independent_fc_case

ESW_DIAGNOSTICS = (
    "esw_clean_anodic", "esw_multiple_local_peaks", "esw_peak_wall_overlap", "esw_no_boundary",
    "esw_short_subthreshold_gap", "esw_passivation_like", "esw_truncated_peak", "esw_fv_transport",
)
FC_DIAGNOSTICS = (
    "fc_ideal", "fc_not_largest", "fc_concentration_response", "fc_diffusion_scan_rates", "fc_absent_reversible_interference",
    "fc_ambiguous_pairs", "fc_fv_nernst", "fc_fv_oxidized_loss",
)

STRESS_SEEDS = (101, 203, 509)
STRESS_STEPS_V = (.0008, .0025, .006)
ESW_STRESS_NOISE = (.001, .012, .027)
FC_STRESS_NOISE = (.0002, .002, .010)


def canonical_cases() -> Iterable[ESWCase | FcCase]:
    for key in ESW_SCENARIO_IDS:
        yield generate_esw_case(key)
    for key in FC_SCENARIO_IDS:
        yield generate_fc_case(key)
    for key in INDEPENDENT_ESW_IDS:
        yield independent_esw_case(key)
    for key in INDEPENDENT_FC_IDS:
        yield independent_fc_case(key)


def _stress_cases() -> Iterable[ESWCase | FcCase]:
    for seed, step, noise in product(STRESS_SEEDS, STRESS_STEPS_V, ESW_STRESS_NOISE):
        yield generate_esw_case("esw_clean_anodic", seed, step_v=step, noise_sigma=noise)
    for seed, step, noise in product(STRESS_SEEDS, STRESS_STEPS_V, FC_STRESS_NOISE):
        yield generate_fc_case("fc_ideal", seed, step_v=step, noise_ma=noise)


def _relative(root: Path, artifact: Path) -> str:
    return artifact.relative_to(root).as_posix()


def _artifacts(root: Path, case: ESWCase | FcCase, result, *, data: bool, plots: bool) -> dict:
    result_files = {}
    if data:
        result_files["manifest"] = _relative(root, export_case(case, root / "data" / "synthetic"))
    if plots:
        from electrochem.visualization import plot_esw_diagnostics, plot_fc_diagnostics

        for keys, folder, plot in ((ESW_DIAGNOSTICS, "esw_diagnostics", plot_esw_diagnostics),
                                   (FC_DIAGNOSTICS, "fc_diagnostics", plot_fc_diagnostics)):
            if case.case_id in keys:
                path = plot(case.data, result, root / "outputs" / folder / f"{case.case_id}.png")
                result_files["diagnostic"] = _relative(root, path)
    return result_files


def _passes_acceptance(row: CaseMeasurement) -> bool:
    if row.method == "ESW":
        return row.released and row.effective_boundary_error_v is not None and abs(row.effective_boundary_error_v) <= .020
    return bool(
        row.released and row.official_assignment_correct and row.official_midpoint_error_v is not None
        and abs(row.official_midpoint_error_v) <= .002 and len(row.peak_errors_v) == 2
        and max(abs(error) for error in row.peak_errors_v) < .001
    )


_IDEAL_CASES = ("esw_clean_anodic", "esw_clean_cathodic", "esw_plateau", "esw_nonuniform",
                "esw_fv_transport", "fc_ideal", "fc_fv_nernst")


def run_validation(
    output_root: str | Path = ".", *, write_data: bool = True, plot: bool = True, include_stress: bool = True,
) -> Path:
    root = Path(output_root).resolve()
    measurements, errors = [], []
    artifacts = {}
    for case in canonical_cases():
        try:
            measurement, result = measure_case(case)
            measurements.append(measurement)
            artifacts[case.case_id] = _artifacts(root, case, result, data=write_data, plots=plot)
        except Exception as error:
            errors.append(CaseFailure(case.case_id, case.seed, type(error).__name__, str(error)))
    records = tuple(measurements)
    by_id = {row.case_id: row for row in records}
    report = benchmark_payload(records, tuple(errors))
    report.update({
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "artifacts": artifacts,
        "ideal_acceptance": {key: key in by_id and _passes_acceptance(by_id[key]) for key in _IDEAL_CASES},
        "catalogue_acceptance": {
            row.case_id: (
                row.released == row.expected_release and row.official_assignment_correct is not False
                and not row.missing_expected_qc and row.expected_local_peaks == row.correctly_classified_local_peaks
            )
            for row in records
        },
        "by_model_level": {level: summarize(row for row in records if row.level == level) for level in ("A", "B")},
    })
    if write_data:
        dataset_file = root / "data" / "synthetic" / "dataset.json"
        dataset_file.parent.mkdir(parents=True, exist_ok=True)
        entries = []
        for item in artifacts.values():
            manifest = json.loads((root / item["manifest"]).read_text(encoding="utf-8"))
            entries.append(manifest["analysis_input"])
        dataset_file.write_text(to_json({"schema_version": 1, "samples": entries}) + "\n", encoding="utf-8")
        report["dataset_manifest"] = _relative(root, dataset_file)
    if include_stress:
        outcomes, failures = evaluate_cases(_stress_cases())
        stratified = []
        for method, noise_levels in (("ESW", ESW_STRESS_NOISE), ("Fc", FC_STRESS_NOISE)):
            for noise, step in product(noise_levels, STRESS_STEPS_V):
                rows = [row for row in outcomes if row.method == method and row.noise == noise and row.requested_step_v == step]
                stratified.append({
                    "method": method, "noise": noise, "requested_step_v": step, **summarize(rows)[method],
                })
        report["stress"] = {"seeds": STRESS_SEEDS, "strata": stratified, "cases": [asdict(row) for row in outcomes],
                            "failures": [asdict(error) for error in failures]}
    output = root / "outputs" / "reports" / "synthetic_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(to_json(report) + "\n", encoding="utf-8")
    if (errors or report.get("stress", {}).get("failures") or not all(report["ideal_acceptance"].values())
            or not all(report["catalogue_acceptance"].values())):
        raise RuntimeError(f"Synthetic validation recorded an acceptance or execution failure. See {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument("--no-datasets", action="store_true", help="Skip exporting synthetic measurement CSVs")
    parser.add_argument("--no-plots", action="store_true", help="Skip rendering diagnostics")
    parser.add_argument("--no-stress", action="store_true", help="Skip the multi-seed noise/resolution matrix")
    args = parser.parse_args()
    print(run_validation(args.output_root, write_data=not args.no_datasets,
                         plot=not args.no_plots, include_stress=not args.no_stress))


if __name__ == "__main__":
    main()
