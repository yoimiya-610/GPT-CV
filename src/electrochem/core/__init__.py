"""Shared electrochemical data contracts and processing."""

from .config import CommonConfig, ImportConfig, IRConfig, ScanConfig, SignalConfig, load_common_config
from .io import read_trace
from .ir import IRResult, apply_ir
from .models import (
    BlankReferenceAlignment,
    CVInput,
    CVTrace,
    Direction,
    IRStatus,
    LSVInput,
    QCFlag,
    ReferenceCalibration,
    Severity,
    SourceInfo,
    SWVData,
    TraceData,
    TraceError,
    TraceMetadata,
)
from .scans import continuous_segments, prepare_trace, split_branches
from .serialization import to_json, to_serializable
from .signal import detect_peaks, fit_robust_line, mad_sigma, refine_peak, smooth_and_differentiate
from .validation import validate_trace

__all__ = [
    "BlankReferenceAlignment", "CVInput", "CVTrace", "CommonConfig", "Direction", "IRConfig", "IRResult", "IRStatus", "ImportConfig",
    "LSVInput", "QCFlag", "ReferenceCalibration", "SWVData", "ScanConfig", "Severity", "SignalConfig",
    "SourceInfo", "TraceData", "TraceError", "TraceMetadata", "apply_ir", "continuous_segments",
    "detect_peaks", "fit_robust_line", "load_common_config", "mad_sigma", "prepare_trace", "read_trace",
    "refine_peak", "smooth_and_differentiate", "split_branches", "to_json", "to_serializable", "validate_trace",
]
