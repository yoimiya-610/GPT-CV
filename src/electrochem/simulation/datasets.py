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
        truth = {item.name: getattr(case.truth, item.name) for item in fields(case.truth)}
        truth["midpoint_v"] = case.truth.midpoint_v
        design = {"experiment_metadata": data.experiment_metadata, "reference_calibration": data.reference_calibration}
    files = []
    for name, trace, details in traces:
        name = f"{name}.csv"
        files.append({"file": name, "sha256": write_trace_csv(root / name, trace), "metadata": trace.metadata,
                      "experiment": details})
    manifest = root / "manifest.json"
    manifest.write_text(to_json({
        "case_id": case.case_id, "sample_id": data.sample_id, "formulation_id": data.formulation_id,
        "synthetic": True, "level": case.level, "seed": case.seed, "parameters": case.parameters,
        "design": design, "truth": truth, "traces": files,
    }) + "\n", encoding="utf-8")
    return manifest
