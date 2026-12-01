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

CurveRole = Literal["spiked", "blank", "difference", "concentration_response"]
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
    qualified_concentration: bool = False
    qualified_scan_rates: bool = False
    qualified_independent_repeats: bool = False
    qualified_swv: bool = False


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
    evidence_level: int = 0
    cross_validation: CrossValidation | None = None


@dataclass(frozen=True, slots=True)
class FcUncertainty:
    numerical_peak_window_v: float | None
    baseline_model_sensitivity_v: float | None
    sampling_resolution_v: float | None
    repeated_cycle_midpoint_span_v: float | None
    known_reference_drift_bound_v: float | None
    unresolved_sources: tuple[str, ...]
    filter_midpoint_sensitivity_v: float | None = None
    independent_midpoint_range_v: float | None = None
    scan_rate_midpoint_range_v: float | None = None
    shared_ru_component_v: float | None = None
    concentration_regression_rmse_ma: float | None = None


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
    cross_experiment: CrossExperimentDiagnostics | None = None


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
    concentration_fit_results: ConcentrationEvidence | None = None
    randles_sevcik_r2: float | None = None
    scan_rate_exponent: float | None = None
    scan_rate_fit_results: ScanRateEvidence | None = None
    swv_comparison: SWVEvidence | None = None
    recommended_action: dict | None = None
    e_li_vs_fc_v: float | None = None
    li_referenced_calibration_uncertainty_v: float | None = None


@dataclass(frozen=True, slots=True)
class LinearRegression:
    slope: float
    intercept: float
    r_squared: float | None
    rmse: float
    loo_rmse: float | None
    slope_standard_error: float | None
    n_levels: int


@dataclass(frozen=True, slots=True)
class TraceAdmission:
    trace_id: str
    concentration_mm: float | None
    scan_rate_v_s: float | None
    replicate_id: str | None
    comparable: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class ConcentrationProfile:
    direction: Direction
    potential_v: FloatArray
    concentrations_mm: tuple[float, ...]
    trace_groups: tuple[tuple[str, ...], ...]
    current_by_concentration_ma: tuple[FloatArray, ...]
    intercept_ma: FloatArray
    slope_ma_per_mm: FloatArray
    rmse_ma: FloatArray
    r_squared: FloatArray
    response_peaks: tuple[PeakCandidate, ...]


@dataclass(frozen=True, slots=True)
class ConcentrationPoint:
    concentration_mm: float
    trace_ids: tuple[str, ...]
    peak_current_ma: float | None
    peak_potential_v: float | None
    half_peak_width_v: float | None


@dataclass(frozen=True, slots=True)
class ConcentrationBranchFit:
    direction: Direction
    points: tuple[ConcentrationPoint, ...]
    peak_fit: LinearRegression | None
    fixed_potential_fit: LinearRegression | None
    response_peak_v: float | None
    peak_potential_span_v: float | None
    relative_shape_change: float | None
    state: EvidenceState
    matrix_interaction: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConcentrationEvidence:
    state: EvidenceState
    score: float | None
    anodic: ConcentrationBranchFit | None
    cathodic: ConcentrationBranchFit | None
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class ScanRatePoint:
    scan_rate_v_s: float
    trace_ids: tuple[str, ...]
    anodic_current_ma: float
    cathodic_current_ma: float
    midpoint_v: float
    delta_ep_v: float
    current_ratio: float


@dataclass(frozen=True, slots=True)
class ScanRateBranchFit:
    diffusion: LinearRegression | None
    surface: LinearRegression | None
    exponent: float | None
    exponent_range: tuple[float, float] | None
    power_coefficient: float | None
    power_current_rmse_ma: float | None
    preferred_model: Literal["diffusion", "surface", "unresolved"]


@dataclass(frozen=True, slots=True)
class ScanRateEvidence:
    state: EvidenceState
    points: tuple[ScanRatePoint, ...]
    anodic: ScanRateBranchFit | None
    cathodic: ScanRateBranchFit | None
    midpoint_span_v: float | None
    delta_ep_span_v: float | None
    current_ratio_span: float | None
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class ReplicateEvidence:
    state: EvidenceState
    replicate_ids: tuple[str, ...]
    trace_ids: tuple[str, ...]
    midpoints_v: tuple[float, ...]
    midpoint_span_v: float | None
    maximum_relative_peak_current_change: float | None


@dataclass(frozen=True, slots=True)
class SWVPeak:
    potential_v: float
    net_peak_value: float
    prominence: float
    width_v: float
    continuous_fit: bool
    background_corrected_net_value: float | None = None


@dataclass(frozen=True, slots=True)
class SWVDiagnostics:
    provided: bool
    compatible: bool
    frequency_hz: float | None
    amplitude_v: float | None
    step_v: float | None
    unit: Literal["mA", "mA/cm²"] | None
    coverage_intervals_v: tuple[tuple[float, float], ...]
    peaks: tuple[SWVPeak, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SWVEvidence:
    state: EvidenceState
    selected_peak: SWVPeak | None
    delta_from_cv_midpoint_v: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class CrossExperimentDiagnostics:
    admissions: tuple[TraceAdmission, ...]
    concentration_profiles: tuple[ConcentrationProfile, ...]
    concentration_assisted_peaks: tuple[PeakCandidate, ...]
    swv: SWVDiagnostics


@dataclass(frozen=True, slots=True)
class CrossValidation:
    concentration: ConcentrationEvidence
    scan_rate: ScanRateEvidence
    independent_repeats: ReplicateEvidence
    swv: SWVEvidence
