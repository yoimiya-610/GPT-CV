"""Results and diagnostic evidence for a single directional sweep."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np

from electrochem.core import Direction, QCFlag
from electrochem.core.models import FloatArray, IndexArray
from electrochem.core.scans import PreparedTrace
from electrochem.core.signal import SignalResult

from .config import ESWConfig


class ESWStatus(str, Enum):
    BOUNDARY_OBSERVED = "BOUNDARY_OBSERVED"
    CENSORED = "CENSORED"
    INSUFFICIENT_TAIL = "INSUFFICIENT_TAIL"
    PASSIVATION_LIKE = "PASSIVATION_LIKE"
    ALREADY_REACTIVE = "ALREADY_REACTIVE"
    REVIEW = "REVIEW"
    INVALID_DATA = "INVALID_DATA"


class ReactionClass(str, Enum):
    LOCAL_PEAK = "LOCAL_PEAK"
    SUSTAINED_REACTION = "SUSTAINED_REACTION"
    OVERLAPPED = "OVERLAPPED"
    PASSIVATION_LIKE = "PASSIVATION_LIKE"
    TRUNCATED_EVENT = "TRUNCATED_EVENT"
    AMBIGUOUS = "AMBIGUOUS"


class CurrentMode(str, Enum):
    DENSITY = "mA/cm²"
    TOTAL = "mA"


class QualityGrade(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class BaselineCandidate:
    basis: Literal["initial", "ocp"]
    potential_range_v: tuple[float, float]
    n_measured: int
    slope_per_v: float
    intercept_at_scan_origin: float
    noise_sigma: float
    structured_deviation: float | None
    reasons: tuple[str, ...]
    r_squared: float | None = None
    rmse: float | None = None
    converged: bool | None = None

    @property
    def accepted(self) -> bool:
        return not self.reasons


@dataclass(frozen=True, slots=True, eq=False)
class ESWSegment:
    branch_index: int
    potential_v: FloatArray
    normalized_potential_v: FloatArray
    source_indices: IndexArray
    interpolated: np.ndarray
    current_signal: FloatArray
    filtered: SignalResult
    baseline: FloatArray | None = None
    normalized_corrected_raw: FloatArray | None = None
    normalized_corrected_smooth: FloatArray | None = None
    normalized_first_derivative: FloatArray | None = None
    normalized_second_derivative: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class ReactionPeak:
    e_onset_v: float | None
    e_peak_v: float
    e_end_v: float | None
    j_peak_ma_cm2: float | None
    corrected_peak_height_ma_cm2: float | None
    i_peak_ma: float | None
    corrected_peak_height_ma: float | None
    peak_prominence: float
    peak_width_v: float
    charge_mc_cm2: float | None
    recovery_fraction: float | None
    cycle2_attenuation_fraction: float | None
    reaction_class: ReactionClass
    qc_flags: tuple[QCFlag, ...]
    charge_mc: float | None = None
    source_index: int | None = None
    source_row: int | None = None


@dataclass(frozen=True, slots=True)
class ChargeEvidence:
    interval_v: tuple[float, float]
    value: float
    unit: Literal["mC", "mC/cm²"]
    basis: Literal["time", "raw_potential_scan_rate"]
    partial: bool = False


@dataclass(frozen=True, slots=True)
class ReactionEvent:
    segment_index: int
    first_observed_v: float
    onset_v: float | None
    end_v: float | None
    observed_end_v: float
    above_threshold_width_v: float
    measured_support_points: int
    reaction_class: ReactionClass
    quiet_recovery_v: float
    recovery_fraction: float | None
    truncated: bool
    peaks: tuple[ReactionPeak, ...]
    charge: ChargeEvidence | None = None
    qc_flags: tuple[QCFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class SustainedReactionRegion:
    segment_index: int
    start_v: float
    end_v: float
    crossing_observed: bool
    width_v: float
    above_threshold_fraction: float
    subthreshold_intervals_v: tuple[tuple[float, float], ...]
    max_subthreshold_gap_v: float
    measured_support_points: int
    positive_slope_fraction: float
    positive_slope_reference_met: bool
    preferred_observation_met: bool


@dataclass(frozen=True, slots=True)
class ThresholdResult:
    configured_threshold: float
    effective_threshold: float
    current_mode: CurrentMode
    definition: Literal["background_corrected", "uncorrected_current"]
    first_onset_potential_v: float | None
    onset_potential_v: float | None
    status: ESWStatus


@dataclass(frozen=True, slots=True)
class LinearFitEvidence:
    interval_v: tuple[float, float]
    slope_per_v: float
    intercept: float
    r_squared: float | None
    rmse: float | None
    n_measured: int


@dataclass(frozen=True, slots=True)
class TangentEvidence:
    background: LinearFitEvidence
    reaction: LinearFitEvidence | None
    intersection_v: float | None
    extrapolation_v: float | None
    rejection_reasons: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.intersection_v is not None and not self.rejection_reasons


@dataclass(frozen=True, slots=True)
class DerivativeEvidence:
    onset_v: float | None
    threshold_per_v: float | None
    quiet_sigma_per_v: float | None
    search_interval_v: tuple[float, float]
    supported_interval_v: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class ExponentialEvidence:
    log10_fit: LinearFitEvidence | None
    growth_score: float
    rejection_reasons: tuple[str, ...] = ()
    exponential_current_rmse: float | None = None
    linear_current_rmse: float | None = None


@dataclass(frozen=True, slots=True)
class OverlapEvidence:
    peak_potentials_v: tuple[float, ...]
    shoulder_potentials_v: tuple[float, ...]
    alternative_onsets_v: tuple[float, ...]
    candidate_interval_v: tuple[float, float] | None
    sensitivity_v: float | None
    risk: float
    severe: bool


@dataclass(frozen=True, slots=True)
class BoundaryVariant:
    method: Literal["baseline", "filter"]
    setting: str | float
    onset_v: float | None
    status: ESWStatus


@dataclass(frozen=True, slots=True)
class ESWUncertainty:
    sample_bracket_v: tuple[float, float] | None
    variants: tuple[BoundaryVariant, ...]
    numerical_range_v: tuple[float, float] | None
    threshold_definition_range_v: tuple[float, float] | None
    ru_component_v: float | None
    unresolved_sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QualityComponent:
    name: str
    weight: float
    score: float
    reason: str


@dataclass(frozen=True, slots=True)
class ESWScoreBreakdown:
    score_kind: Literal["boundary", "censoring"]
    components: tuple[QualityComponent, ...]
    raw_score: float
    cap: float
    cap_reasons: tuple[str, ...]
    grade: QualityGrade


@dataclass(frozen=True, slots=True)
class ConditionCheck:
    comparable: bool
    mismatches: tuple[str, ...]
    missing_required: tuple[str, ...]
    missing_optional: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CyclePeakComparison:
    cycle1_peak_index: int
    cycle2_peak_index: int | None
    peak_shift_v: float | None
    current_attenuation_fraction: float | None
    charge_attenuation_fraction: float | None
    cycle1_charge: ChargeEvidence | None
    cycle2_charge: ChargeEvidence | None


@dataclass(frozen=True, slots=True)
class CycleComparison:
    conditions: ConditionCheck
    cycle2_status: ESWStatus
    cycle2_qc_flags: tuple[QCFlag, ...]
    sustained_boundary_shift_v: float | None
    peak_comparisons: tuple[CyclePeakComparison, ...]
    unmatched_cycle2_peaks: tuple[int, ...]
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class WindowEstimate:
    width_v: float | None = None
    lower_bound_v: float | None = None
    lower_bound_inclusive: bool | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ESWWindowResult:
    anodic: ESWResult
    cathodic: ESWResult
    conditions: ConditionCheck
    first: WindowEstimate
    sustained: WindowEstimate
    qc_flags: tuple[QCFlag, ...]

    @property
    def esw_first_v(self) -> float | None:
        return self.first.width_v

    @property
    def esw_sustained_v(self) -> float | None:
        return self.sustained.width_v


@dataclass(frozen=True, slots=True, eq=False)
class ESWDiagnostics:
    prepared: PreparedTrace
    segments: tuple[ESWSegment, ...]
    baseline_candidates: tuple[BaselineCandidate, ...]
    selected_baseline: BaselineCandidate | None
    scan_origin_v: float | None
    axis_basis: Literal["exported", "ir_corrected"] | None
    complete_observation: bool
    candidate_first_onset_v: float | None
    forward_sustained_onset_v: float | None
    reverse_sustained_region: SustainedReactionRegion | None
    sensitivity: tuple[ThresholdResult, ...]
    raw_threshold_result: ThresholdResult | None
    tangent: TangentEvidence | None = None
    derivative: DerivativeEvidence | None = None
    exponential: ExponentialEvidence | None = None
    overlap: OverlapEvidence | None = None
    uncertainty: ESWUncertainty | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ESWResult:
    sample_id: str
    formulation_id: str
    direction: Direction
    first_onset_potential_v: float | None
    onset_potential_v: float | None
    current_mode: CurrentMode | None
    threshold_used_ma_cm2: float | None
    noise_sigma_ma_cm2: float | None
    threshold_used_ma: float | None
    noise_sigma_ma: float | None
    reaction_events: tuple[ReactionEvent, ...]
    localized_reaction_peaks: tuple[ReactionPeak, ...]
    sustained_reaction_region: SustainedReactionRegion | None
    censored_limit_v: float | None
    censoring_direction: Literal["right"] | None
    censoring_relation: Literal[">", "<"] | None
    qc_flags: tuple[QCFlag, ...]
    status: ESWStatus
    diagnostics: ESWDiagnostics
    analysis_config: ESWConfig
    tangent_onset_v: float | None = None
    derivative_onset_v: float | None = None
    exponential_growth_score: float | None = None
    cycle_comparison: CycleComparison | None = None
    confidence_score: float | None = None
    score_breakdown: ESWScoreBreakdown | None = None
    uncertainty_v: float | None = None
    recommended_action: dict | None = None
    quality_grade: QualityGrade | None = None
    first_reaction_censored: bool = False
