"""Deterministic data processing for electrochemical screening."""

from .batch import AnalysisRecord, analyze_esw_batch, analyze_fc_batch
from .esw import analyze_esw, analyze_esw_window
from .fc import analyze_fc_peaks, convert_potential_to_fc
from .recommendations import ExperimentConstraints, ExperimentRecommendation, recommend_next_experiment

__all__ = [
    "AnalysisRecord", "ExperimentConstraints", "ExperimentRecommendation", "analyze_esw", "analyze_esw_batch",
    "analyze_esw_window", "analyze_fc_batch", "analyze_fc_peaks", "convert_potential_to_fc", "recommend_next_experiment",
    "plot_esw_diagnostics", "plot_fc_diagnostics",
]


def __getattr__(name: str):
    if name in ("plot_esw_diagnostics", "plot_fc_diagnostics"):
        from . import visualization

        return getattr(visualization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
