"""Export per-sample evidence and batch descriptors."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .batch import AnalysisFailure, AnalysisRecord
from .core import to_json
from .esw import ESWResult, ESWWindowResult
from .fc import FcResult

REPORT_SCHEMA_VERSION = 1

SUMMARY_FIELDS = (
    "index", "sample_id", "formulation_id", "analysis", "outcome", "analysis_status", "data_origin",
    "direction", "reference_electrode", "electrode_material", "scan_rate_v_s",
    "esw_first_onset_v", "esw_sustained_onset_v", "esw_censored_limit_v", "esw_censoring_relation",
    "esw_first_width_v", "esw_first_lower_bound_v", "esw_first_lower_bound_inclusive", "esw_sustained_width_v",
    "esw_sustained_lower_bound_v", "esw_sustained_lower_bound_inclusive", "esw_quality_grade",
    "esw_threshold_ma_cm2", "esw_threshold_ma",
    "fc_e_pa_corr_v", "fc_e_pc_corr_v", "fc_e_mid_candidate_v", "fc_e_half_v", "fc_delta_ep_corr_v", "fc_ipc_ipa_ratio",
    "fc_identity_score", "fc_reference_quality_score", "confidence_score", "uncertainty_v",
    "qc_codes", "next_action", "failure_code", "failure_reason", "analysis_time_utc", "elapsed_seconds",
    "software_version", "algorithm_version", "report_path", "diagnostic_paths", "artifact_failure_codes",
)


def write_sample_report(
    path: Path, record: AnalysisRecord, *, diagnostics: list[str], artifact_failures: list[AnalysisFailure],
) -> None:
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION, "outcome": record.outcome, "data_origin": record.data_origin,
        "analysis": record, "diagnostics": diagnostics, "artifact_failures": artifact_failures,
    }
    path.write_text(to_json(payload) + "\n", encoding="utf-8")


def summary_row(
    record: AnalysisRecord, report_path: str | None, diagnostics: list[str], artifact_failures: list[AnalysisFailure],
) -> dict:
    result = record.result
    flags = list(result.qc_flags) if result is not None else []
    primary_metadata = record.sources[0].metadata if record.sources else None
    if isinstance(result, FcResult) and result.diagnostics.prepared_spiked is not None:
        primary_metadata = result.diagnostics.prepared_spiked.trace.metadata
    row = dict.fromkeys(SUMMARY_FIELDS)
    row.update({
        "index": record.index, "analysis": record.method, "sample_id": record.sample_id,
        "formulation_id": record.formulation_id, "outcome": record.outcome, "data_origin": record.data_origin,
        "analysis_time_utc": record.analysis_time_utc.isoformat(), "elapsed_seconds": record.elapsed_seconds,
        "software_version": record.software_version, "algorithm_version": record.algorithm_version,
        "report_path": report_path, "diagnostic_paths": "; ".join(diagnostics),
        "artifact_failure_codes": "; ".join(failure.code for failure in artifact_failures),
    })
    if primary_metadata is not None:
        row.update(reference_electrode=primary_metadata.reference_electrode,
                   electrode_material=primary_metadata.electrode_material, scan_rate_v_s=primary_metadata.scan_rate_v_s)
    if record.recommendation is not None:
        row["next_action"] = record.recommendation.action
    if record.failure is not None:
        row.update(failure_code=record.failure.code, failure_reason=record.failure.message)
        if record.failure.finding is not None:
            flags.append(record.failure.finding)
    if isinstance(result, ESWResult):
        row.update(
            analysis_status=result.status.value, direction=result.direction.value,
            esw_first_onset_v=result.first_onset_potential_v, esw_sustained_onset_v=result.onset_potential_v,
            esw_censored_limit_v=result.censored_limit_v, esw_censoring_relation=result.censoring_relation,
            esw_quality_grade=result.quality_grade.value if result.quality_grade is not None else None,
            esw_threshold_ma_cm2=result.threshold_used_ma_cm2, esw_threshold_ma=result.threshold_used_ma,
            confidence_score=result.confidence_score, uncertainty_v=result.uncertainty_v,
        )
    elif isinstance(result, ESWWindowResult):
        if result.sustained.width_v is not None:
            status = "WINDOW_MEASURED"
        elif result.sustained.lower_bound_v is not None:
            status = "WINDOW_LOWER_BOUND"
        else:
            status = "WINDOW_UNRESOLVED"
        row.update(
            analysis_status=status, esw_first_width_v=result.first.width_v,
            esw_first_lower_bound_v=result.first.lower_bound_v,
            esw_first_lower_bound_inclusive=result.first.lower_bound_inclusive,
            esw_sustained_width_v=result.sustained.width_v,
            esw_sustained_lower_bound_v=result.sustained.lower_bound_v,
            esw_sustained_lower_bound_inclusive=result.sustained.lower_bound_inclusive,
        )
        flags.extend(result.anodic.qc_flags)
        flags.extend(result.cathodic.qc_flags)
    elif isinstance(result, FcResult):
        row.update(
            analysis_status=result.status.value, fc_e_pa_corr_v=result.e_pa_corr_v, fc_e_pc_corr_v=result.e_pc_corr_v,
            fc_e_mid_candidate_v=result.e_mid_candidate_v, fc_e_half_v=result.e_half_v, fc_delta_ep_corr_v=result.delta_ep_corr_v,
            fc_ipc_ipa_ratio=result.ipc_ipa_ratio, fc_identity_score=result.identity_score,
            fc_reference_quality_score=result.reference_quality_score,
            confidence_score=result.confidence_score, uncertainty_v=result.uncertainty_v,
        )
    row["qc_codes"] = "; ".join(dict.fromkeys(flag.code for flag in flags))
    return row


def _csv_value(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        # Keep instrument-supplied labels inert when the CSV is opened in a spreadsheet.
        return "'" + value
    return value


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SUMMARY_FIELDS)
        writer.writerows([_csv_value(row[column]) for column in SUMMARY_FIELDS] for row in rows)


def _xlsx_table(sheet, headers: tuple[str, ...], rows: Iterable[Iterable]) -> None:
    sheet.append(headers)
    for row in rows:
        sheet.append(tuple(ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value for value in row))
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            elif isinstance(cell.value, float):
                cell.number_format = "0.000000"
    sheet.freeze_panes = "C2"
    sheet.sheet_view.showGridLines = False
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="24456A")
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    sheet.row_dimensions[1].height = 32
    for i, header in enumerate(headers, 1):
        labels = [sheet.cell(row=row_index, column=i) for row_index in range(2, sheet.max_row + 1)]
        if header in ("sha256", "normalized_trace_sha256"):
            width = 68
        elif header in ("path", "qc_codes", "failure_reason", "diagnostic_paths"):
            width = 48
        elif header in ("sample_id", "formulation_id", "analysis_status", "next_action"):
            longest = max((len(cell.value) for cell in labels if isinstance(cell.value, str)), default=0)
            width = min(44, max(22, longest + 4))
        else:
            width = min(26, max(12, len(header) + 7))
        sheet.column_dimensions[get_column_letter(i)].width = width
        if header in ("path", "qc_codes", "failure_reason", "sample_id", "formulation_id"):
            for cell in labels:
                if isinstance(cell.value, str) and len(cell.value) > width:
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
                    previous = sheet.row_dimensions[cell.row].height or 15
                    sheet.row_dimensions[cell.row].height = max(previous, min(60, 15 * (1 + len(cell.value) // width)))


def write_xlsx(path: Path, rows: Iterable[dict], source_rows: Iterable[tuple]) -> None:
    book = Workbook()
    samples = book.active
    samples.title = "Samples"
    _xlsx_table(samples, SUMMARY_FIELDS, ([row[column] for column in SUMMARY_FIELDS] for row in rows))
    sources = book.create_sheet("Sources")
    source_fields = ("index", "sample_id", "role", "path", "sha256", "normalized_trace_sha256", "synthetic",
                     "sheet_name", "reference_electrode", "electrode_material", "units")
    _xlsx_table(sources, source_fields, source_rows)
    book.save(path)
