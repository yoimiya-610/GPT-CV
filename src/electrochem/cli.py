"""Command-line entry points for screening and synthetic validation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import yaml

from .batch import ALGORITHM_VERSIONS, SOFTWARE_VERSION, AnalysisFailure, describe_failure, failed_record, run_record
from .core import CommonConfig, Direction, load_common_config, to_json
from .dataset import DatasetLoader, identifier, read_dataset, read_mapping
from .esw import ESWConfig, ESWResult, ESWWindowResult, load_esw_config
from .fc import FcConfig, FcResult, load_fc_config
from .recommendations import ExperimentConstraints
from .reporting import REPORT_SCHEMA_VERSION, summary_row, write_csv, write_sample_report, write_xlsx


def _execute_sample(index: int, entry, base: Path, configs: dict, constraints: ExperimentConstraints):
    method, sample_id, formulation_id, loader, config = "unknown", None, None, None, None
    stage = "manifest"
    try:
        if not isinstance(entry, dict) or any(not isinstance(key, str) for key in entry):
            raise ValueError("Each dataset sample must be a mapping with string keys")
        options = dict(entry)
        sample_id = identifier(options.pop("sample_id", None), "sample_id")
        formulation_id = identifier(options.pop("formulation_id", sample_id), "formulation_id")
        method = identifier(options.pop("method", None), "method")
        if method not in ALGORITHM_VERSIONS:
            raise ValueError("method must be esw, esw-window or fc")
        config = configs[method]
        loader = DatasetLoader(base, config.common.import_config, metadata=options.pop("metadata", {}),
                               synthetic=options.pop("synthetic", False))
        stage = "input"
        data = loader.load(method, options, sample_id, formulation_id)
    except Exception as error:
        sources = () if loader is None else tuple(loader.sources)
        record = failed_record(index, method, sample_id, formulation_id, config, sources, stage, error)
        if isinstance(entry, dict) and all(isinstance(key, str) for key in entry):
            record = replace(record, input_parameters={"manifest_entry": entry})
        return record, None
    return run_record(index, method, data, config, constraints, sample_id=sample_id,
                      formulation_id=formulation_id, declared_sources=tuple(loader.sources)), data


def _render(root: Path, record, data, formats: tuple[str, ...], style: str, dpi: int) -> tuple[list[str], list]:
    result = record.result
    if not formats or result is None:
        return [], []
    from .visualization import plot_esw_diagnostics, plot_fc_diagnostics

    successful, failures = [], []
    if isinstance(result, ESWWindowResult):
        panels = (("-anodic", plot_esw_diagnostics, data[0], result.anodic),
                  ("-cathodic", plot_esw_diagnostics, data[1], result.cathodic))
    elif isinstance(result, ESWResult):
        panels = (("", plot_esw_diagnostics, data, result),)
    elif isinstance(result, FcResult):
        panels = (("", plot_fc_diagnostics, data, result),)
    for suffix, draw, input_model, output_model in panels:
        for format_name in formats:
            target = root / "diagnostics" / f"{record.index:04d}{suffix}.{format_name}"
            try:
                draw(input_model, output_model, target, style=style, dpi=dpi)
            except Exception as error:
                failures.append(describe_failure(f"diagnostic {target.name}", error))
            else:
                successful.append(target.relative_to(root).as_posix())
    return successful, failures


def _source_rows(record):
    for source in record.sources:
        metadata = source.metadata
        yield (record.index, record.sample_id, source.role, source.path, source.sha256, source.normalized_trace_sha256,
               source.synthetic, source.sheet_name, None if metadata is None else metadata.reference_electrode,
               None if metadata is None else metadata.electrode_material, to_json(source.units, indent=None))


def _log(stream, event: str, **details) -> None:
    stream.write(to_json({"time_utc": datetime.now(timezone.utc), "event": event, **details}, indent=None) + "\n")
    stream.flush()


def _write_record(root: Path, record, diagnostics: list[str], errors: list[AnalysisFailure]) -> str | None:
    path = root / "reports" / f"{record.index:04d}.json"
    try:
        write_sample_report(path, record, diagnostics=diagnostics, artifact_failures=errors)
    except (ValueError, TypeError) as error:
        errors.append(describe_failure("report_serialization", error))
        fallback = replace(record, input_parameters={}, result=None)
        write_sample_report(path, fallback, diagnostics=diagnostics, artifact_failures=errors)
    return path.relative_to(root).as_posix()


def _run_batch(args, entries: list, base: Path, manifest: Path | None) -> int:
    common = load_common_config(args.common_config) if args.common_config else CommonConfig()
    esw = load_esw_config(args.esw_config, common=common) if args.esw_config else ESWConfig(common=common)
    fc = load_fc_config(args.fc_config, common=common) if args.fc_config else FcConfig(common=common)
    configs = {"esw": esw, "esw-window": esw, "fc": fc}
    constraints = ExperimentConstraints(**read_mapping(args.constraints)) if args.constraints else ExperimentConstraints()
    formats = tuple(dict.fromkeys(args.format or ("json", "csv")))
    plot_formats = tuple(dict.fromkeys(args.plot_format or (("png",) if args.diagnostics else ())))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = args.output_dir.resolve() / f"run-{stamp}-{uuid4().hex[:8]}"
    (root / "reports").mkdir(parents=True)
    log_path = root / "analysis.log"
    rows, sources = [], []
    failed_samples, failed_artifact_samples = 0, 0
    with log_path.open("w", encoding="utf-8") as log:
        _log(log, "batch_started", samples=len(entries), software_version=SOFTWARE_VERSION, manifest=manifest)
        for index, entry in enumerate(entries, 1):
            record, data = _execute_sample(index, entry, base, configs, constraints)
            if record.failure is not None:
                failed_samples += 1
            try:
                diagnostics, errors = _render(root, record, data, plot_formats, args.plot_style, args.dpi)
            except Exception as error:
                diagnostics, errors = [], [describe_failure("diagnostics", error)]
            try:
                path = _write_record(root, record, diagnostics, errors)
            except Exception as error:
                path = None
                errors.append(describe_failure("report", error))
            if errors:
                failed_artifact_samples += 1
            row = summary_row(record, path, diagnostics, errors)
            rows.append(row)
            if "xlsx" in formats:
                sources.extend(_source_rows(record))
            _log(log, "sample_finished", index=index, sample_id=record.sample_id, method=record.method,
                 outcome=record.outcome, analysis_status=row["analysis_status"], elapsed_seconds=record.elapsed_seconds,
                 qc_codes=row["qc_codes"], report=path, failure=record.failure, artifact_failures=errors)
        writers = {"csv": lambda path: write_csv(path, rows), "xlsx": lambda path: write_xlsx(path, rows, sources)}
        totals = {
            "samples": len(rows), "completed": len(rows) - failed_samples, "failed": failed_samples,
            "samples_with_artifact_failures": failed_artifact_samples,
        }
        export_failures = []
        for name in ("csv", "xlsx"):
            if name in formats:
                try:
                    writers[name](root / f"summary.{name}")
                except Exception as error:
                    export_failures.append(describe_failure(f"summary {name}", error))
        if "json" in formats:
            try:
                (root / "batch.json").write_text(to_json({
                    "schema_version": REPORT_SCHEMA_VERSION, "software_version": SOFTWARE_VERSION,
                    "manifest": manifest, "totals": totals, "samples": rows,
                    "summary_export_failures": export_failures,
                }) + "\n", encoding="utf-8")
            except Exception as error:
                export_failures.append(describe_failure("summary json", error))
        _log(log, "batch_finished", **totals, summary_export_failures=export_failures)
    print(root)
    return int(bool(failed_samples or failed_artifact_samples or export_failures))


def _simple_entries(args) -> list:
    if args.sample_id is not None and len(args.files) != 1:
        raise ValueError("--sample-id requires one file")
    metadata = read_mapping(args.metadata) if args.metadata else {}
    if args.command == "fc" and args.blank is not None and len(args.files) != 1:
        raise ValueError("--blank requires one file. Use a dataset manifest for multiple blank controls.")
    if args.command == "esw" and args.cycle2 is not None and len(args.files) != 1:
        raise ValueError("--cycle2 requires one file")
    output = []
    for path in args.files:
        sample_id = path.stem if args.sample_id is None else args.sample_id
        sample = {
            "sample_id": sample_id, "formulation_id": args.formulation_id or sample_id, "method": args.command,
            "synthetic": args.synthetic_data,
        }
        if args.command == "esw":
            sample.update(trace=str(path), direction=args.direction, ocp_v=args.ocp_v, metadata=metadata)
            if args.cycle2 is not None:
                sample["cycle2_data"] = str(args.cycle2)
        else:
            details = {"solvent_id": args.solvent_id, "dilution_fraction": args.dilution_fraction}
            sample["traces"] = [{"trace": {"path": str(path), "metadata": metadata}, "fc_concentration_mm": args.concentration_mm,
                                 "reference_drift_bound_v": args.reference_drift_bound_v, **details}]
            if args.blank is not None:
                blank_metadata = read_mapping(args.blank_metadata) if args.blank_metadata else {}
                sample["blank_cv"] = {"trace": {"path": str(args.blank), "metadata": blank_metadata},
                                      "fc_concentration_mm": 0.0, **details}
        output.append(sample)
    return output


def _analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--common-config", type=Path, help="Shared preprocessing and import YAML")
    parser.add_argument("--esw-config", type=Path, help="ESW configuration override YAML")
    parser.add_argument("--fc-config", type=Path, help="Fc configuration override YAML")
    parser.add_argument("--constraints", type=Path, help="Permitted experiment ranges YAML")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--format", choices=("json", "csv", "xlsx"), action="append",
                        help="Batch summary format, repeatable. Default: json and csv")
    parser.add_argument("--diagnostics", action="store_true", help="Render PNG diagnostics")
    parser.add_argument("--plot-format", choices=("png", "svg", "pdf"), action="append",
                        help="Enable diagnostic graphics and select the format, repeatable")
    parser.add_argument("--plot-style", choices=("color", "monochrome"), default="color")
    parser.add_argument("--dpi", type=int, default=300)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="electrochem", description=__doc__)
    parser.add_argument("--version", action="version", version=SOFTWARE_VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    esw = commands.add_parser("esw", help="Analyze one or more directional voltammetry exports")
    esw.add_argument("--direction", choices=(Direction.ANODIC.value, Direction.CATHODIC.value), required=True)
    esw.add_argument("--ocp-v", type=float)
    esw.add_argument("--cycle2", type=Path)
    fc = commands.add_parser("fc", help="Analyze one or more Fc CV exports")
    fc.add_argument("--blank", type=Path)
    fc.add_argument("--blank-metadata", type=Path)
    fc.add_argument("--concentration-mm", type=float, help="Fc concentration in mmol/L")
    fc.add_argument("--solvent-id")
    fc.add_argument("--dilution-fraction", type=float)
    fc.add_argument("--reference-drift-bound-v", type=float)
    for subcommand in (esw, fc):
        subcommand.add_argument("files", nargs="+", type=Path)
        subcommand.add_argument("--sample-id")
        subcommand.add_argument("--formulation-id")
        subcommand.add_argument("--metadata", type=Path, help="TraceMetadata fields in YAML")
        subcommand.add_argument("--synthetic-data", action="store_true", help="Label these inputs as synthetic data")
        _analysis_options(subcommand)
    dataset = commands.add_parser("dataset", help="Analyze a mixed YAML or JSON sample manifest")
    dataset.add_argument("manifest", type=Path)
    _analysis_options(dataset)
    synthetic = commands.add_parser("synthetic", help="Generate synthetic cases and run the validation matrix")
    synthetic.add_argument("--output-dir", type=Path, default=Path.cwd())
    synthetic.add_argument("--no-datasets", action="store_true")
    synthetic.add_argument("--no-plots", action="store_true")
    synthetic.add_argument("--no-stress", action="store_true")
    tests = commands.add_parser("test", help="Run the project test suite with pytest")
    tests.add_argument("pytest_args", nargs=argparse.REMAINDER, help="Arguments after -- are passed to pytest")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "test":
            raw = args.pytest_args
            return subprocess.run([sys.executable, "-m", "pytest", *(raw[1:] if raw[:1] == ["--"] else raw)],
                                  check=False).returncode
        if args.command == "synthetic":
            from .simulation.validate import run_validation

            print(run_validation(args.output_dir, write_data=not args.no_datasets,
                                 plot=not args.no_plots, include_stress=not args.no_stress))
            return 0
        if args.dpi < 1:
            raise ValueError("--dpi must be positive")
        if args.command == "dataset":
            manifest = args.manifest.resolve()
            return _run_batch(args, read_dataset(manifest), manifest.parent, manifest)
        if args.command == "fc" and args.blank_metadata is not None and args.blank is None:
            raise ValueError("--blank-metadata requires --blank")
        return _run_batch(args, _simple_entries(args), Path.cwd(), None)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1
