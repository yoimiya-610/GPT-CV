"""Sample-level batch execution and traceable analysis records."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import Literal

import numpy as np

from .core import CVInput, ImportConfig, LSVInput, QCFlag, TraceData, TraceError, TraceMetadata
from .core.models import UnitConversion
from .esw import ESWConfig, ESWResult, ESWStatus, ESWWindowResult, analyze_esw, analyze_esw_window
from .fc import FcConfig, FcResult, FcStatus, analyze_fc_peaks
from .recommendations import ExperimentConstraints, ExperimentRecommendation, recommend_next_experiment

Method = Literal["esw", "esw-window", "fc"]
AnalysisInput = LSVInput | tuple[LSVInput, LSVInput] | CVInput
AnalysisConfig = ESWConfig | FcConfig
AnalysisResult = ESWResult | ESWWindowResult | FcResult

try:
    SOFTWARE_VERSION = version("electrochem-analysis")
except PackageNotFoundError:
    SOFTWARE_VERSION = "0.1.0+source"

ALGORITHM_VERSIONS = {"esw": "esw-1.2", "esw-window": "esw-window-1.2", "fc": "fc-1.2"}
_TRACE_UNITS = {
    "potential_v": "V", "current_a": "A", "current_density_ma_cm2": "mA/cm²",
    "time_s": "s", "programmed_potential_v": "V",
}


@dataclass(frozen=True, slots=True)
class TraceProvenance:
    role: str
    path: str | None = None
    sha256: str | None = None
    normalized_trace_sha256: str | None = None
    sheet_name: str | None = None
    metadata: TraceMetadata | None = None
    synthetic: bool | None = None
    conversions: tuple[UnitConversion, ...] = ()
    units: dict[str, str] = field(default_factory=dict)
    import_config: ImportConfig | None = None


@dataclass(frozen=True, slots=True)
class AnalysisFailure:
    stage: str
    code: str
    message: str
    finding: QCFlag | None = None


@dataclass(frozen=True, slots=True)
class AnalysisRecord:
    index: int
    method: str
    sample_id: str | None
    formulation_id: str | None
    analysis_time_utc: datetime
    elapsed_seconds: float
    software_version: str
    algorithm_version: str | None
    config: AnalysisConfig | None
    sources: tuple[TraceProvenance, ...]
    result: AnalysisResult | None = None
    recommendation: ExperimentRecommendation | None = None
    failure: AnalysisFailure | None = None
    input_parameters: dict = field(default_factory=dict)

    @property
    def outcome(self) -> str:
        return "failed" if self.failure is not None else "completed"

    @property
    def data_origin(self) -> str:
        flags = {source.synthetic for source in self.sources}
        if flags == {True}:
            return "synthetic"
        if flags == {False}:
            return "experimental"
        if flags == {True, False}:
            return "mixed"
        return "undetermined"


def _normalized_hash(trace: TraceData) -> str:
    digest = sha256(b"electrochem-normalized-trace-v1\0")
    for name in _TRACE_UNITS:
        values = getattr(trace, name)
        if values is not None:
            array = np.asarray(values, dtype="<f8")
            digest.update(name.encode("ascii") + b"\0")
            digest.update(array.size.to_bytes(8, "little"))
            digest.update(array.tobytes())
    return digest.hexdigest()


def trace_provenance(role: str, trace: TraceData) -> TraceProvenance:
    source = trace.source
    return TraceProvenance(
        role=role, path=source.path, sha256=source.sha256, sheet_name=source.sheet_name, metadata=trace.metadata,
        normalized_trace_sha256=_normalized_hash(trace) if source.sha256 is None else None,
        synthetic=source.synthetic, conversions=source.conversions,
        units={key: unit for key, unit in _TRACE_UNITS.items() if getattr(trace, key) is not None},
    )


def _lsv_sources(data: LSVInput, role: str) -> list[TraceProvenance]:
    sources = [trace_provenance(role, data.trace)]
    if data.cycle2_data is not None:
        sources.append(trace_provenance(f"{role}.cycle2", data.cycle2_data))
    return sources


def _sources(data: AnalysisInput) -> tuple[TraceProvenance, ...]:
    if isinstance(data, LSVInput):
        return tuple(_lsv_sources(data, "lsv"))
    if isinstance(data, tuple):
        return tuple(_lsv_sources(data[0], "anodic") + _lsv_sources(data[1], "cathodic"))
    sources = [trace_provenance(f"traces.{i}", item.trace) for i, item in enumerate(data.traces)]
    sources.extend(trace_provenance(f"concentration_series.{i}", item.trace)
                   for i, item in enumerate(data.concentration_series))
    if data.blank_cv is not None:
        sources.append(trace_provenance("blank_cv", data.blank_cv.trace))
    if data.swv_data is not None:
        sources.append(trace_provenance("swv_data", data.swv_data.net_current_trace))
    return tuple(sources)


def _check_input(method: Method, data: AnalysisInput) -> None:
    if method == "esw" and isinstance(data, LSVInput) or method == "fc" and isinstance(data, CVInput):
        return
    if method == "esw-window" and isinstance(data, tuple) and len(data) == 2 and all(
        isinstance(item, LSVInput) for item in data
    ):
        return
    raise TypeError(f"Invalid input for {method} analysis")


def _parameters(data: AnalysisInput) -> dict:
    if isinstance(data, tuple):
        return {"anodic": _parameters(data[0]), "cathodic": _parameters(data[1])}
    if isinstance(data, LSVInput):
        return {"direction": data.direction, "ocp_v": data.ocp_v}
    excluded = {"sample_id", "formulation_id", "traces", "blank_cv", "concentration_series", "swv_data"}
    values = {item.name: getattr(data, item.name) for item in fields(data) if item.name not in excluded}
    for name in ("traces", "blank_cv", "concentration_series"):
        models = getattr(data, name)
        if models is not None:
            entries = models if isinstance(models, tuple) else (models,)
            values[name] = [{item.name: getattr(model, item.name) for item in fields(model) if item.name != "trace"}
                            for model in entries]
    if data.swv_data is not None:
        values["swv_data"] = {item.name: getattr(data.swv_data, item.name) for item in fields(data.swv_data)
                              if item.name != "net_current_trace"}
    return values


def describe_failure(stage: str, error: Exception) -> AnalysisFailure:
    if isinstance(error, TraceError):
        return AnalysisFailure(stage, error.finding.code, str(error), error.finding)
    return AnalysisFailure(stage, type(error).__name__, str(error))


def failed_record(
    index: int, method: str, sample_id: str | None, formulation_id: str | None, config: AnalysisConfig | None,
    sources: tuple[TraceProvenance, ...], stage: str, error: Exception,
) -> AnalysisRecord:
    return AnalysisRecord(index, method, sample_id, formulation_id, datetime.now(timezone.utc), 0.0, SOFTWARE_VERSION,
                          ALGORITHM_VERSIONS.get(method), config, sources, failure=describe_failure(stage, error))


def run_record(
    index: int, method: Method, data: AnalysisInput, config: AnalysisConfig,
    constraints: ExperimentConstraints | None = None, *, sample_id: str | None = None,
    formulation_id: str | None = None, declared_sources: tuple[TraceProvenance, ...] | None = None,
) -> AnalysisRecord:
    """Run the same single-sample analysis used by both batch entry points."""
    started = datetime.now(timezone.utc)
    timer = perf_counter()
    sources, result, recommendation, failure, parameters = declared_sources or (), None, None, None, {}
    stage = "analysis"
    try:
        _check_input(method, data)
        subject = data[0] if isinstance(data, tuple) else data
        sample_id = subject.sample_id if sample_id is None else sample_id
        formulation_id = subject.formulation_id if formulation_id is None else formulation_id
        if declared_sources is None:
            sources = _sources(data)
        parameters = _parameters(data)
        if isinstance(data, LSVInput):
            result = analyze_esw(data, config)
        elif isinstance(data, CVInput):
            result = analyze_fc_peaks(data, config)
        else:
            result = analyze_esw_window(*data, config)
        components = (result.anodic, result.cathodic) if isinstance(result, ESWWindowResult) else (result,)
        invalid = [item for item in components if item.status in (ESWStatus.INVALID_DATA, FcStatus.INVALID_DATA)]
        if invalid:
            flags = [flag.code for item in invalid for flag in item.qc_flags if flag.severity.value == "error"]
            message = "Analysis rejected the acquisition as invalid."
            if flags:
                message += " " + ", ".join(dict.fromkeys(flags))
            failure = AnalysisFailure(stage, "INVALID_DATA", message)
        stage = "recommendation"
        recommendation = recommend_next_experiment(result, constraints)
    except Exception as error:
        failure = describe_failure(stage, error)
    return AnalysisRecord(index, method, sample_id, formulation_id, started, perf_counter() - timer, SOFTWARE_VERSION,
                          ALGORITHM_VERSIONS[method], config, sources, result, recommendation, failure, parameters)


def analyze_esw_batch(
    dataset: Iterable[LSVInput | tuple[LSVInput, LSVInput]], config: ESWConfig | None = None, *,
    constraints: ExperimentConstraints | None = None,
) -> tuple[AnalysisRecord, ...]:
    """Analyze directional sweeps or paired windows, preserving input order and failures."""
    config = ESWConfig() if config is None else config
    if not isinstance(config, ESWConfig):
        raise TypeError("ESW batch requires an ESWConfig")
    return tuple(run_record(index, "esw-window" if isinstance(item, tuple) else "esw", item, config, constraints)
                 for index, item in enumerate(dataset, 1))


def analyze_fc_batch(
    dataset: Iterable[CVInput], config: FcConfig | None = None, *, constraints: ExperimentConstraints | None = None,
) -> tuple[AnalysisRecord, ...]:
    """Analyze Fc CV experiments, preserving input order and failures."""
    config = FcConfig() if config is None else config
    if not isinstance(config, FcConfig):
        raise TypeError("Fc batch requires a FcConfig")
    return tuple(run_record(index, "fc", item, config, constraints) for index, item in enumerate(dataset, 1))
