"""Traceable peak, evidence, and validation results for Fc/Fc⁺ CV analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np

from electrochem.core import BlankReferenceAlignment, Direction, QCFlag, ReferenceCalibration
from electrochem.core.models import FloatArray, IndexArray
from electrochem.core.scans import PreparedTrace
from electrochem.core.signal import PeakFit

from .config import FcConfig

CurveRole = Literal["spiked", "blank", "difference"]
AxisBasis = Literal["exported", "ir_corrected"]


class FcStatus(str, Enum):
    PASS = "PASS"
    INVALID_DATA = "INVALID_DATA"
    NO_FC_FOUND = "NO_FC_FOUND"
    IDENTITY_UNCERTAIN = "IDENTITY_UNCERTAIN"
    MULTI_PEAK_AMBIGUOUS = "MULTI_PEAK_AMBIGUOUS"
    FC_QUALITY_LOW = "FC_QUALITY_LOW"


class EvidenceState(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_PROVIDED = "NOT_PROVIDED"
    UNUSABLE = "UNUSABLE"


@dataclass(frozen=True, slots=True)
class ScoreItem:
    name: str
    weight: float
    state: EvidenceState
    score: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class EvidenceScore:
    conditional_score: float | None
    coverage: float
    cap: float
    score: float | None
    items: tuple[ScoreItem, ...]
    gate_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FcScoreBreakdown:
    identity: EvidenceScore
    reference_quality: EvidenceScore


@dataclass(frozen=True, slots=True)
class EvidenceCoverage:
    identity: float
    reference_quality: float
    qualified_blank: bool
    independent_stability_evidence: bool
    temporal_stability_verified: bool


@dataclass(frozen=True, slots=True)
class CycleSelection:
    trace_id: str
    cycle_index: int | None
    available_cycles: tuple[int, ...]
    complete: bool
    reason: str
    switch_source_index: int | None
    switch_exported_v: float | None
    switch_analysis_v: float | None
    switch_current_ma: float | None


@dataclass(frozen=True, slots=True, eq=False)
class FcCurve:
    curve_id: str
    role: CurveRole
    direction: Direction
    branch_index: int
    source_indices: IndexArray
    interpolated: np.ndarray
    potential_v: FloatArray
    potential_raw_v: FloatArray
    axis_basis: AxisBasis
    current_ma: FloatArray
    total_current_ma: FloatArray
    elapsed_from_switch_s: FloatArray | None
    time_basis: Literal["measured", "scan_rate"] | None


@dataclass(frozen=True, slots=True, eq=False)
class DifferentialCurve:
    curve: FcCurve
    blank_curve_id: str
    sample_curve_id: str
    blank_interpolated_ma: FloatArray
    common_interval_v: tuple[float, float]


@dataclass(frozen=True, slots=True)
class BlankComparison:
    measurements_present: bool
    eligible: bool
    incompatible_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    resistance_change_ohm: float | None
    reference_alignment: BlankReferenceAlignment | None
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class BaselineFit:
    method: Literal["linear", "cottrell", "exponential"]
    potential_interval_v: tuple[float, float]
    time_interval_s: tuple[float, float] | None
    time_basis: Literal["measured", "scan_rate"] | None
    intercept_ma: float
    coefficient: float
    time_parameter_s: float | None
    n_measured: int
    rmse_ma: float
    noise_sigma_ma: float
    r_squared: float | None
    extrapolation_v: float
    blocked_validation_rmse_ma: float | None = None


@dataclass(frozen=True, slots=True)
class PeakBaseline:
    selected: BaselineFit | None
    alternatives: tuple[BaselineFit, ...]
    current_sensitivity_ma: float | None
    peak_position_sensitivity_v: float | None


@dataclass(frozen=True, slots=True)
class PeakCandidate:
    peak_id: str
    curve_id: str
    direction: Direction
    branch_index: int
    source_index: int
    potential_v: float
    potential_raw_v: float
    potential_corr_v: float | None
    measured_current_ma: float | None
    corrected_current_ma: float | None
    prominence_ma: float
    width_v: float
    half_peak_potential_v: float | None
    half_peak_width_v: float | None
    peak_symmetry: float | None
    snr: float | None
    overlap: bool
    baseline: PeakBaseline
    peak_fit: PeakFit | None
    raw_peak_fit: PeakFit | None
    peak_window_sensitivity_v: float | None
    detected_on: tuple[CurveRole, ...]
    is_differential_only: bool
    qc_flags: tuple[QCFlag, ...]
    proposal: Literal["extremum", "local_detrending"] = "extremum"


@dataclass(frozen=True, slots=True)
class CyclePeakEvidence:
    compared_cycles: tuple[int, ...]
    midpoint_span_v: float | None
    maximum_peak_shift_v: float | None
    maximum_relative_current_change: float | None
    maximum_background_change_ma: float | None
    stable: bool | None


@dataclass(frozen=True, slots=True)
class BlankPeakEvidence:
    state: EvidenceState
    anodic_match_id: str | None
    cathodic_match_id: str | None
    anodic_snr: float | None
    cathodic_snr: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class PeakPairCandidate:
    pair_id: str
    anodic: PeakCandidate
    cathodic: PeakCandidate
    e_mid_raw_v: float
    e_mid_corr_v: float | None
    e_mid_candidate_v: float
    delta_ep_raw_v: float
    delta_ep_corr_v: float | None
    delta_e_ir_v: float | None
    ipc_ipa_ratio: float | None
    nicholson_current_ratio: float | None
    theoretical_delta_ep_v: float
    theoretical_half_peak_width_v: float
    blank_evidence: BlankPeakEvidence
    cycle_evidence: CyclePeakEvidence
    identity_score: float | None
    reference_quality_score: float | None
    scores: FcScoreBreakdown
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class FcUncertainty:
    numerical_peak_window_v: float | None
    baseline_model_sensitivity_v: float | None
    sampling_resolution_v: float | None
    repeated_cycle_midpoint_span_v: float | None
    known_reference_drift_bound_v: float | None
    unresolved_sources: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FcDiagnostics:
    prepared_spiked: PreparedTrace | None
    prepared_blank: PreparedTrace | None
    spiked_selection: CycleSelection | None
    blank_selection: CycleSelection | None
    spiked_curves: tuple[FcCurve, ...]
    blank_curves: tuple[FcCurve, ...]
    differential_curves: tuple[DifferentialCurve, ...]
    native_peaks: tuple[PeakCandidate, ...]
    blank_peaks: tuple[PeakCandidate, ...]
    differential_peaks: tuple[PeakCandidate, ...]
    blank_comparison: BlankComparison
    gate_reasons: tuple[str, ...]
    reference_electrode: str | None
    reference_calibration: ReferenceCalibration | None
    temperature_k: float | None
    temperature_assumed: bool
    uncertainty: FcUncertainty | None
    raw_axis_peaks: tuple[PeakCandidate, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FcResult:
    sample_id: str
    formulation_id: str
    status: FcStatus
    qc_flags: tuple[QCFlag, ...]
    diagnostics: FcDiagnostics
    analysis_config: FcConfig
    evidence_level: int
    evidence_coverage: EvidenceCoverage | None = None
    e_pa_raw_v: float | None = None
    e_pc_raw_v: float | None = None
    e_pa_corr_v: float | None = None
    e_pc_corr_v: float | None = None
    e_half_raw_v: float | None = None
    e_half_corr_v: float | None = None
    e_half_v: float | None = None
    e_mid_candidate_v: float | None = None
    delta_ep_raw_v: float | None = None
    delta_ep_corr_v: float | None = None
    delta_e_ir_v: float | None = None
    i_pa_ma: float | None = None
    i_pc_ma: float | None = None
    ipc_ipa_ratio: float | None = None
    peak_half_width_v: tuple[float | None, float | None] | None = None
    identity_score: float | None = None
    reference_quality_score: float | None = None
    confidence_score: float | None = None
    uncertainty_v: float | None = None
    peak_fit_rmse: float | None = None
    potential_resolution_v: float | None = None
    top_candidates: tuple[PeakPairCandidate, ...] = ()
    all_candidates: tuple[PeakPairCandidate, ...] = ()
    score_breakdown: FcScoreBreakdown | None = None
    concentration_fit_results: dict | None = None
    randles_sevcik_r2: float | None = None
    scan_rate_exponent: float | None = None
    scan_rate_fit_results: dict | None = None
    swv_comparison: dict | None = None
    recommended_action: dict | None = None
