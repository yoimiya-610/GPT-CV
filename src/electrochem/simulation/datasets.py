"""Write self-describing synthetic records with explicit instrument columns."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import fields
from pathlib import Path

import numpy as np

from electrochem.core import CVTrace, TraceData, to_json

from .fixtures import ESWCase, FcCase


def write_trace_csv(path: Path, trace: TraceData) -> str:
    columns = {
        "potential_v": trace.potential_v,
        "current_a": trace.current_a,
        "current_density_ma_cm2": trace.current_density_ma_cm2,
        "time_s": trace.time_s,
        "programmed_potential_v": trace.programmed_potential_v,
    }
    columns = {name: value for name, value in columns.items() if value is not None}
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in zip(*columns.values()):
            writer.writerow([format(float(value), ".17g") if np.isfinite(value) else "" for value in row])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cv_metadata(cv: CVTrace) -> dict:
    return {item.name: getattr(cv, item.name) for item in fields(cv) if item.name != "trace"}


def export_case(case: ESWCase | FcCase, directory: str | Path) -> Path:
    """Write measured CSVs and the definitions necessary to reproduce the case."""
    if Path(case.case_id).name != case.case_id or case.case_id in ("", ".", ".."):
        raise ValueError("Case identifiers must be simple directory names")
    root = Path(directory) / case.case_id
    root.mkdir(parents=True, exist_ok=True)
    data = case.data
    if isinstance(case, ESWCase):
        traces = [("lsv", data.trace, {})]
        if data.cycle2_data is not None:
            traces.append(("cycle_2", data.cycle2_data, {}))
        truth = {item.name: getattr(case.truth, item.name) for item in fields(case.truth)
                 if item.name not in ("potential_v", "faradaic")}
        truth["definition_grid_points"] = case.truth.potential_v.size
        design = {"direction": data.direction, "ocp_v": data.ocp_v}
    else:
        traces = [(f"cv_{i}", item.trace, _cv_metadata(item)) for i, item in enumerate(data.traces)]
        traces += [(f"dose_{i}", item.trace, _cv_metadata(item)) for i, item in enumerate(data.concentration_series)]
        if data.blank_cv is not None:
            traces.append(("blank", data.blank_cv.trace, _cv_metadata(data.blank_cv)))
        if data.swv_data is not None:
            swv = {item.name: getattr(data.swv_data, item.name) for item in fields(data.swv_data)
                   if item.name != "net_current_trace"}
            traces.append(("swv", data.swv_data.net_current_trace, swv))
        truth = {item.name: getattr(case.truth, item.name) for item in fields(case.truth)}
        truth["midpoint_v"] = case.truth.midpoint_v
        design = {"experiment_metadata": data.experiment_metadata, "reference_calibration": data.reference_calibration}
    files, trace_inputs = [], {}
    for name, trace, details in traces:
        filename = f"{name}.csv"
        files.append({"file": filename, "sha256": write_trace_csv(root / filename, trace), "metadata": trace.metadata,
                      "experiment": details})
        trace_inputs[name] = {"trace": {"path": f"{case.case_id}/{filename}", "metadata": trace.metadata}, **details}
    analysis = {"sample_id": data.sample_id, "formulation_id": data.formulation_id, "synthetic": True}
    if isinstance(case, ESWCase):
        analysis.update(method="esw", **trace_inputs["lsv"], **design)
        if "cycle_2" in trace_inputs:
            analysis["cycle2_data"] = trace_inputs["cycle_2"]["trace"]
    else:
        analysis.update(
            method="fc", traces=[trace_inputs[f"cv_{i}"] for i in range(len(data.traces))],
            concentration_series=[trace_inputs[f"dose_{i}"] for i in range(len(data.concentration_series))],
            blank_cv=trace_inputs.get("blank"), swv_data=trace_inputs.get("swv"), **design,
            replicate_id=data.replicate_id, prior_window_v=data.prior_window_v,
            blank_reference_alignment=data.blank_reference_alignment,
        )
    manifest = root / "manifest.json"
    manifest.write_text(to_json({
        "case_id": case.case_id, "sample_id": data.sample_id, "formulation_id": data.formulation_id,
        "synthetic": True, "level": case.level, "seed": case.seed, "parameters": case.parameters,
        "design": design, "truth": truth, "traces": files, "analysis_input": analysis,
    }) + "\n", encoding="utf-8")
    return manifest
