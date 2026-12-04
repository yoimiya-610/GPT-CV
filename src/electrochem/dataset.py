"""Load dataset records into the existing typed LSV and CV inputs."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from .batch import AnalysisInput, TraceProvenance, trace_provenance
from .core import (
    BlankReferenceAlignment, CVInput, CVTrace, Direction, ImportConfig, LSVInput, ReferenceCalibration, SWVData,
    TraceData, TraceMetadata, read_trace,
)
from .core.config import read_yaml


def read_mapping(path: str | Path) -> dict:
    return _mapping(read_yaml(path), f"Contents of {path}")


def _mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return dict(value)


def _sequence(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def read_dataset(path: str | Path) -> list:
    """Read the manifest first. Individual sample validation belongs to execution."""
    content = read_mapping(path)
    if set(content) != {"schema_version", "samples"} or type(content["schema_version"]) is not int or content["schema_version"] != 1:
        raise ValueError("Dataset requires schema_version: 1 and a samples list")
    rows = _sequence(content["samples"], "samples")
    if not rows:
        raise ValueError("Dataset samples must not be empty")
    return rows


def _file_hash(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            return digest.hexdigest()
    except OSError:
        return None


class DatasetLoader:
    def __init__(self, base: Path, config: ImportConfig, *, metadata: dict, synthetic: bool) -> None:
        if type(synthetic) is not bool:
            raise ValueError("synthetic must be true or false")
        self.base = base
        self.config = config
        self.metadata = _mapping(metadata, "metadata")
        self.synthetic = synthetic
        self.sources: list[TraceProvenance] = []

    def trace(self, value: Any, role: str) -> TraceData:
        options = {"path": value} if isinstance(value, str) else _mapping(value, role)
        path = (self.base / identifier(options.pop("path", None), f"{role}.path")).resolve()
        position = len(self.sources)
        self.sources.append(TraceProvenance(role=role, path=str(path), synthetic=self.synthetic))
        try:
            synthetic = options.pop("synthetic", self.synthetic)
            if type(synthetic) is not bool:
                raise ValueError(f"{role}.synthetic must be true or false")
            overrides = _mapping(options.pop("import_config", {}), f"{role}.import_config")
            for name in ("column_map", "units"):
                if name in overrides:
                    local = _mapping(overrides[name], f"{role}.import_config.{name}")
                    overrides[name] = getattr(self.config, name) | local
            config = replace(self.config, **overrides)
            fields = _mapping(options.pop("metadata", {}), f"{role}.metadata")
            metadata = TraceMetadata(**(self.metadata | fields))
            self.sources[position] = replace(self.sources[position], synthetic=synthetic, metadata=metadata,
                                             import_config=config, sheet_name=config.sheet_name)
            if options:
                raise ValueError(f"Unknown {role} trace fields: {', '.join(sorted(options))}")
            trace = read_trace(path, config, metadata=metadata, synthetic=synthetic)
        except Exception:
            self.sources[position] = replace(self.sources[position], sha256=_file_hash(path))
            raise
        self.sources[position] = replace(trace_provenance(role, trace), import_config=config)
        return trace

    def lsv(self, options: dict, sample_id: str, formulation_id: str, *,
            role: str = "lsv", forced_direction: Direction | None = None) -> LSVInput:
        options = dict(options)
        identifier_value = identifier(options.pop("sample_id", sample_id), f"{role}.sample_id")
        direction = Direction(options.pop("direction", forced_direction))
        if forced_direction is not None and direction is not forced_direction:
            raise ValueError(f"{role} must use direction {forced_direction.value}")
        trace = self.trace(options.pop("trace", None), role)
        cycle = options.pop("cycle2_data", None)
        return LSVInput(sample_id=identifier_value, formulation_id=formulation_id, trace=trace, direction=direction,
                        cycle2_data=None if cycle is None else self.trace(cycle, f"{role}.cycle2"), **options)

    def cv_trace(self, value: Any, role: str, formulation_id: str) -> CVTrace:
        options = {"trace": value} if isinstance(value, str) else _mapping(value, role)
        trace_id = identifier(options.pop("trace_id", role), f"{role}.trace_id")
        options.setdefault("formulation_id", formulation_id)
        return CVTrace(trace_id=trace_id, trace=self.trace(options.pop("trace", None), role), **options)

    def cv(self, options: dict, sample_id: str, formulation_id: str) -> CVInput:
        options = dict(options)
        traces = _sequence(options.pop("traces", None), "traces")
        doses = _sequence(options.pop("concentration_series", []), "concentration_series")
        declared_blank = options.pop("blank_cv", None)
        declared_swv = options.pop("swv_data", None)
        for key, model in (("reference_calibration", ReferenceCalibration), ("blank_reference_alignment", BlankReferenceAlignment)):
            if options.get(key) is not None:
                options[key] = model(**_mapping(options[key], key))
        main = tuple(self.cv_trace(value, f"traces.{i}", formulation_id) for i, value in enumerate(traces))
        series = tuple(self.cv_trace(value, f"concentration_series.{i}", formulation_id) for i, value in enumerate(doses))
        blank = None if declared_blank is None else self.cv_trace(declared_blank, "blank_cv", formulation_id)
        swv = None
        if declared_swv is not None:
            settings = _mapping(declared_swv, "swv_data")
            settings.setdefault("formulation_id", formulation_id)
            swv = SWVData(net_current_trace=self.trace(settings.pop("trace", None), "swv_data"), **settings)
        records = (*main, *series, blank) if blank is not None else (*main, *series)
        if len({trace.trace_id for trace in records}) != len(records):
            raise ValueError("Fc trace identifiers must be unique within a sample")
        return CVInput(sample_id=sample_id, formulation_id=formulation_id, traces=main, blank_cv=blank,
                       concentration_series=series, swv_data=swv, **options)

    def load(self, method: str, options: dict, sample_id: str, formulation_id: str) -> AnalysisInput:
        if method == "esw":
            return self.lsv(options, sample_id, formulation_id)
        if method == "fc":
            return self.cv(options, sample_id, formulation_id)
        if set(options) != {"anodic", "cathodic"}:
            raise ValueError("An esw-window sample requires anodic and cathodic records")
        anodic = self.lsv(_mapping(options["anodic"], "anodic"), sample_id, formulation_id,
                          role="anodic", forced_direction=Direction.ANODIC)
        cathodic = self.lsv(_mapping(options["cathodic"], "cathodic"), sample_id, formulation_id,
                           role="cathodic", forced_direction=Direction.CATHODIC)
        return anodic, cathodic
