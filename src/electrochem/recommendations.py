"""Select the next evidence-gathering step from a completed analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

import numpy as np

from .esw.models import ESWResult, ESWStatus, ESWWindowResult, QualityGrade
from .fc.models import FcResult, FcStatus


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentConstraints:
    minimum_potential_v: float | None = None
    maximum_potential_v: float | None = None
    reference_electrode: str | None = None
    maximum_fc_concentration_mm: float | None = None

    def __post_init__(self) -> None:
        bounds = (self.minimum_potential_v, self.maximum_potential_v)
        if any(value is not None and (isinstance(value, bool) or not isfinite(value)) for value in bounds):
            raise ValueError("Potential bounds must be finite")
        if any(value is not None for value in bounds) and not (
            isinstance(self.reference_electrode, str) and self.reference_electrode.strip()
        ):
            raise ValueError("Potential bounds require an explicit reference electrode")
        if all(value is not None for value in bounds) and bounds[0] >= bounds[1]:
            raise ValueError("Potential bounds must be increasing")
        maximum = self.maximum_fc_concentration_mm
        if maximum is not None and (isinstance(maximum, bool) or not isfinite(maximum) or maximum <= 0):
            raise ValueError("Maximum Fc concentration must be finite and positive")


@dataclass(frozen=True, slots=True)
class ExperimentRecommendation:
    action: str
    reason: str
    priority: Literal["HIGH", "MEDIUM", "NONE"]
    suggested_parameters: Mapping[str, str | float] = field(default_factory=dict)
    required_metadata: tuple[str, ...] = ()
    expected_information_gain: str | None = None
    estimated_experiment_cost: str | None = None
    safety_constraints: ExperimentConstraints = field(default_factory=ExperimentConstraints)
    requires_manual_approval: bool = True


def _esw_step(result: ESWResult, constraints: ExperimentConstraints) -> ExperimentRecommendation:
    flags = {flag.code for flag in result.qc_flags}
    status = result.status
    config = result.analysis_config
    if status is ESWStatus.BOUNDARY_OBSERVED and result.quality_grade is QualityGrade.PASS:
        return _complete("The apparent stability boundary passed quality checks.", constraints)
    if flags & {"HIGH_IR_DROP", "IR_AXIS_DISTORTED", "IR_METADATA_CONFLICT", "IR_COMPENSATION_AMOUNT_DISAGREEMENT",
                "OVERCOMPENSATION_POSSIBLE"}:
        return ExperimentRecommendation("CHECK_SOLUTION_RESISTANCE", "Ohmic correction may distort the potential axis.",
                                        "HIGH", required_metadata=("r_u_ohm", "ir_compensation_status"),
                                        safety_constraints=constraints)
    if "PEAK_WALL_OVERLAP_SEVERE" in flags:
        return ExperimentRecommendation("REPEAT_AT_ADDITIONAL_SCAN_RATE",
                                        "An independent or slower sweep can help separate the local peak and sustained reaction.",
                                        "HIGH", required_metadata=("scan_rate_v_s", "electrode_preparation"),
                                        safety_constraints=constraints)
    if status is ESWStatus.PASSIVATION_LIKE or "PASSIVATION_LIKE_RESPONSE" in flags:
        return ExperimentRecommendation("REPEAT_FRESH_ELECTRODE_TWO_CYCLES",
                                        "Compare current decay and peak charge across two cycles on a fresh electrode.",
                                        "MEDIUM", required_metadata=("electrode_preparation", "cycle_index"),
                                        safety_constraints=constraints)
    if ("BASELINE_UNRELIABLE" in flags
            or (result.noise_sigma_ma_cm2 or 0) * config.noise_multiplier > config.absolute_threshold_ma_cm2
            or (result.noise_sigma_ma or 0) * config.noise_multiplier > config.absolute_threshold_ma):
        return ExperimentRecommendation("CHECK_ACQUISITION_NOISE", "Inspect the current range, connections and sampling in the quiet region.",
                                        "HIGH", required_metadata=("current_range", "sampling_interval"),
                                        safety_constraints=constraints)
    if status in (ESWStatus.CENSORED, ESWStatus.INSUFFICIENT_TAIL):
        trace = result.diagnostics.prepared.trace
        sign = result.direction.sign
        extremes = [float(np.max(sign * axis[np.isfinite(axis)]))
                    for axis in (trace.potential_v, trace.programmed_potential_v)
                    if axis is not None and np.isfinite(axis).any()]
        limit = constraints.maximum_potential_v if sign == 1 else constraints.minimum_potential_v
        reference = constraints.reference_electrode
        matches_scale = reference == trace.metadata.reference_electrode and reference is not None
        allows_extension = matches_scale and limit is not None and bool(extremes) and sign * limit > max(extremes)
        parameters = {"direction": result.direction.value}
        if allows_extension:
            parameters.update({"permitted_sweep_limit_v": limit, "reference_electrode": reference})
        reason = ("The last peak needs a post-peak observation interval." if status is ESWStatus.INSUFFICIENT_TAIL
                  else "The sweep ended before a sustained boundary was confirmed.")
        if not allows_extension:
            return ExperimentRecommendation("REVIEW_SWEEP_LIMITS", reason + " Verify the permitted range on the sample reference.",
                                            "HIGH", parameters, ("permitted_potential_range_v", "reference_electrode"),
                                            safety_constraints=constraints)
        action = "EXTEND_POST_PEAK_OBSERVATION" if status is ESWStatus.INSUFFICIENT_TAIL else "EXTEND_ESW_SWEEP"
        return ExperimentRecommendation(action, reason, "MEDIUM", parameters,
                                        ("permitted_potential_range_v", "reference_electrode"),
                                        expected_information_gain="More observation beyond the current endpoint.",
                                        safety_constraints=constraints)
    if status is ESWStatus.INVALID_DATA:
        return ExperimentRecommendation("CHECK_ACQUISITION", "Review the instrument export and sampling support.",
                                        "HIGH", required_metadata=("potential_resolution_v", "scan_rate_v_s"),
                                        safety_constraints=constraints)
    return ExperimentRecommendation("REPEAT_OR_REVIEW_ESW",
                                    "Review the baseline, boundary disagreement and the observed scan range before repeating.",
                                    "MEDIUM", required_metadata=("scan_rate_v_s", "reference_electrode"),
                                    safety_constraints=constraints)


def _complete(reason: str, constraints: ExperimentConstraints) -> ExperimentRecommendation:
    return ExperimentRecommendation("COMPLETE", reason, "NONE", safety_constraints=constraints,
                                    requires_manual_approval=False)


def _fc_step(result: FcResult, constraints: ExperimentConstraints) -> ExperimentRecommendation:
    flags = {flag.code for flag in result.qc_flags}
    if result.e_half_v is not None and result.status is FcStatus.PASS:
        return _complete("Fc attribution and reference quality meet the release criteria.", constraints)
    if result.status is FcStatus.INVALID_DATA:
        return ExperimentRecommendation("CHECK_CV_ACQUISITION", "Verify both scan branches and the peak sampling.",
                                        "HIGH", required_metadata=("potential_resolution_v", "scan_rate_v_s"),
                                        safety_constraints=constraints)
    if flags & {"REFERENCE_DRIFT", "FC_CYCLE_MIDPOINT_DRIFT", "FC_REPLICATE_DISAGREEMENT"}:
        return ExperimentRecommendation("CHECK_REFERENCE_AND_REPEAT", "Inspect reference drift and repeatability.",
                                        "HIGH", required_metadata=("reference_electrode", "reference_drift_bound_v"),
                                        safety_constraints=constraints)
    if flags & {"HIGH_IR_DROP", "IR_AXIS_DISTORTED", "FC_MIDPOINT_IR_SENSITIVE", "IR_METADATA_CONFLICT",
                "IR_COMPENSATION_AMOUNT_DISAGREEMENT"}:
        return ExperimentRecommendation("CHECK_SOLUTION_RESISTANCE", "The remaining ohmic drop may bias peak positions.",
                                        "HIGH", required_metadata=("r_u_ohm", "ir_compensation_status"),
                                        safety_constraints=constraints)
    if result.status is FcStatus.MULTI_PEAK_AMBIGUOUS or "INSUFFICIENT_CONCENTRATION_EVIDENCE" in flags:
        concentration = result.analysis_config.additional_fc_concentration_mm
        maximum = constraints.maximum_fc_concentration_mm
        parameters = {"fc_concentration_mm": concentration} if maximum is not None and 0 < concentration <= maximum else {}
        action = ("ADDITIONAL_CONCENTRATION_CV" if result.status is FcStatus.MULTI_PEAK_AMBIGUOUS
                  else "REPEAT_FC_CONCENTRATION_SERIES")
        return ExperimentRecommendation(action, "Compare how the two branches respond to a matched change in Fc dose.",
                                        "HIGH", parameters, ("fc_concentration_mm", "dilution_fraction", "formulation_id"),
                                        "Discrimination of Fc from concentration-independent peaks.",
                                        safety_constraints=constraints)
    if result.diagnostics.prepared_blank is None or flags & {"BLANK_MISMATCH", "BLANK_METADATA_INCOMPLETE"}:
        return ExperimentRecommendation("MATCHED_BLANK_CV", "Acquire a comparable CV before adding Fc.",
                                        "HIGH", required_metadata=("formulation_id", "scan_rate_v_s", "solvent_id",
                                                                   "reference_electrode", "dilution_fraction"),
                                        expected_information_gain="Comparison with native peaks and baseline.",
                                        safety_constraints=constraints)
    if flags & {"FC_INSTABILITY_POSSIBLE", "REACTION_DEPLETION_POSSIBLE", "FC_MATRIX_INTERACTION_POSSIBLE"}:
        return ExperimentRecommendation("CHECK_FC_REVERSIBILITY", "Review the background and reaction history. Compare scans at different rates.",
                                        "HIGH", required_metadata=("scan_rate_v_s", "cycle_index", "sample_state"),
                                        safety_constraints=constraints)
    separation = result.delta_ep_corr_v
    if separation is not None and separation > result.analysis_config.delta_ep_warning_high_v:
        return ExperimentRecommendation("CHECK_FC_KINETICS", "Check resistance and compare peak separation across scan rates.",
                                        "HIGH", required_metadata=("scan_rate_v_s", "r_u_ohm"), safety_constraints=constraints)
    return ExperimentRecommendation("REVIEW_FC_DIFFERENCE_OR_SWV",
                                    "Use a matched difference, concentration response or SWV to resolve assignment and reference quality.",
                                    "MEDIUM", required_metadata=("formulation_id", "reference_electrode", "fc_concentration_mm"),
                                    safety_constraints=constraints)


def recommend_next_experiment(
    result: ESWResult | ESWWindowResult | FcResult, constraints: ExperimentConstraints | None = None,
) -> ExperimentRecommendation:
    """Return one prioritized advisory action with the applicable experiment constraints."""
    constraints = ExperimentConstraints() if constraints is None else constraints
    if isinstance(result, FcResult):
        return _fc_step(result, constraints)
    if isinstance(result, ESWResult):
        return _esw_step(result, constraints)
    if isinstance(result, ESWWindowResult):
        if not result.conditions.comparable:
            fields = result.conditions.mismatches + result.conditions.missing_required
            return ExperimentRecommendation("MATCH_WINDOW_CONDITIONS", "Use comparable independent anodic and cathodic sweeps.",
                                            "HIGH", required_metadata=fields, safety_constraints=constraints)
        if any(flag.code in {"WINDOW_FIRST_BOUNDARIES_INVERTED", "WINDOW_SUSTAINED_BOUNDARIES_INVERTED"}
               for flag in result.qc_flags):
            return ExperimentRecommendation("REVIEW_WINDOW_BOUNDARIES",
                                            "Check the direction and common potential scale of both boundaries.",
                                            "HIGH", required_metadata=("reference_electrode", "reference_scale_id"),
                                            safety_constraints=constraints)
        order = {"HIGH": 2, "MEDIUM": 1, "NONE": 0}
        steps = (_esw_step(result.anodic, constraints), _esw_step(result.cathodic, constraints))
        step = max(steps, key=lambda item: order[item.priority])
        if step.priority != "NONE":
            return step
        if result.sustained.width_v is None:
            return ExperimentRecommendation("REVIEW_WINDOW_BOUNDARIES",
                                            "A combined sustained window could not be resolved.",
                                            "MEDIUM", safety_constraints=constraints)
        return _complete("Both directional boundaries form a qualified sustained window.", constraints)
    raise TypeError("Expected an ESWResult, ESWWindowResult, or FcResult")
