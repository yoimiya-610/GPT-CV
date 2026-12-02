"""Evaluate synthetic cases without conflating omission, error, or misassignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from time import perf_counter
from typing import Iterable, Literal

import numpy as np

from electrochem.esw import ESWResult, analyze_esw
from electrochem.fc import FcResult, analyze_fc_peaks

from .fixtures import ESWCase, FcCase, reference_crossings


@dataclass(frozen=True, slots=True)
class CaseMeasurement:
    case_id: str
    seed: int
    level: str
    method: Literal["ESW", "Fc"]
    state: str
    noise: float
    requested_step_v: float
    expected_release: bool
    released: bool
    seconds: float
    missing_expected_qc: tuple[str, ...]
    nominal_boundary_error_v: float | None = None
    effective_boundary_error_v: float | None = None
    peak_errors_v: tuple[float, ...] = ()
    midpoint_error_v: float | None = None
    official_midpoint_error_v: float | None = None
    candidate_expected: bool = False
    candidate_present: bool = False
    candidate_correct: bool = False
    official_assignment_correct: bool | None = None
    expected_local_peaks: int = 0
    correctly_classified_local_peaks: int = 0
    effective_threshold: float | None = None
    declared_threshold: float | None = None


@dataclass(frozen=True, slots=True)
class CaseFailure:
    case_id: str
    seed: int
    exception_type: str
    message: str


def _peak_classes(case: ESWCase, result: ESWResult, tolerance_v: float) -> tuple[int, int]:
    expected = case.truth.expected_peak_class
    if expected is None:
        return 0, 0
    candidates = list(result.localized_reaction_peaks)
    matched = 0
    for location in case.truth.local_peak_v:
        if not candidates:
            break
        nearest = min(candidates, key=lambda peak: abs(peak.e_peak_v - location))
        if abs(nearest.e_peak_v - location) <= tolerance_v:
            candidates.remove(nearest)
            matched += nearest.reaction_class.value == expected
    return len(case.truth.local_peak_v), matched


def _esw_measurement(case: ESWCase, result: ESWResult, missing: tuple[str, ...], duration: float,
                     match_tolerance_v: float) -> CaseMeasurement:
    config = result.analysis_config
    measured_threshold = result.threshold_used_ma_cm2 or result.threshold_used_ma
    reference = None
    if measured_threshold is not None:
        _, reference = reference_crossings(
            case.truth.potential_v, case.truth.faradaic, measured_threshold,
            minimum_width_v=config.minimum_sustained_width_v, occupancy=config.above_threshold_fraction,
            maximum_gap_v=config.maximum_gap_v, terminal_floor_fraction=config.hysteresis_fraction,
        )
    observed = result.onset_potential_v
    nominal = case.truth.sustained_onset_v
    expected, correct = _peak_classes(case, result, match_tolerance_v)
    return CaseMeasurement(
        case.case_id, case.seed, case.level, "ESW", result.status.value, case.parameters["noise_sigma"],
        case.parameters["step_v"], case.truth.publish_expected, observed is not None, duration, missing,
        nominal_boundary_error_v=None if nominal is None or observed is None or not case.truth.publish_expected
        else observed - nominal,
        effective_boundary_error_v=None if reference is None or observed is None or not case.truth.publish_expected
        else observed - reference,
        expected_local_peaks=expected, correctly_classified_local_peaks=correct,
        effective_threshold=measured_threshold, declared_threshold=case.truth.threshold,
    )


def _fc_measurement(case: FcCase, result: FcResult, missing: tuple[str, ...], duration: float,
                    match_tolerance_v: float) -> CaseMeasurement:
    truth = case.truth
    pair = result.top_candidates[0] if result.top_candidates else None
    expected_pair = truth.midpoint_v is not None
    errors = ()
    if expected_pair and pair is not None:
        peak_a = pair.anodic.potential_corr_v
        peak_c = pair.cathodic.potential_corr_v
        if peak_a is not None and peak_c is not None:
            differences = (peak_a - truth.e_pa_v, peak_c - truth.e_pc_v)
            if max(abs(error) for error in differences) <= match_tolerance_v:
                errors = differences
    correct = bool(errors)
    released = result.e_half_v is not None
    midpoint = None if not correct or result.e_mid_candidate_v is None else result.e_mid_candidate_v - truth.midpoint_v
    official_midpoint = result.e_half_v - truth.midpoint_v if correct and released else None
    return CaseMeasurement(
        case.case_id, case.seed, case.level, "Fc", result.status.value, case.parameters["noise_ma"],
        case.parameters["step_v"], truth.publish_expected, released, duration, missing,
        peak_errors_v=errors, midpoint_error_v=midpoint, official_midpoint_error_v=official_midpoint,
        candidate_expected=expected_pair, candidate_present=pair is not None, candidate_correct=correct,
        official_assignment_correct=(correct if released else None),
    )


def measure_case(
    case: ESWCase | FcCase, *, match_tolerance_v: float = .025,
) -> tuple[CaseMeasurement, ESWResult | FcResult]:
    start = perf_counter()
    result = analyze_esw(case.data) if isinstance(case, ESWCase) else analyze_fc_peaks(case.data)
    duration = perf_counter() - start
    flags = {flag.code for flag in result.qc_flags}
    missing = tuple(code for code in case.truth.expected_qc if code not in flags)
    if isinstance(case, ESWCase):
        return _esw_measurement(case, result, missing, duration, match_tolerance_v), result
    return _fc_measurement(case, result, missing, duration, match_tolerance_v), result


def evaluate_cases(cases: Iterable[ESWCase | FcCase]) -> tuple[tuple[CaseMeasurement, ...], tuple[CaseFailure, ...]]:
    """Run independently; one invalid case must not hide its siblings' outcomes."""
    measurements, failures = [], []
    for case in cases:
        try:
            measurement, _ = measure_case(case)
            measurements.append(measurement)
        except Exception as error:
            failures.append(CaseFailure(case.case_id, case.seed, type(error).__name__, str(error)))
    return tuple(measurements), tuple(failures)


def _error_statistics(errors: Iterable[float]) -> dict:
    values = tuple(errors)
    n = len(values)
    return {"n": n, "mae_mv": None if not n else 1000 * sum(abs(x) for x in values) / n,
            "rmse_mv": None if not n else 1000 * sqrt(sum(x**2 for x in values) / n)}


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def summarize(measurements: Iterable[CaseMeasurement]) -> dict:
    rows = tuple(measurements)
    summary = {}
    for method in ("ESW", "Fc"):
        selected = [row for row in rows if row.method == method]
        expected = [row for row in selected if row.expected_release]
        withheld = [row for row in selected if not row.expected_release]
        released = [row for row in selected if row.released]
        correct_releases = [row for row in released if row.expected_release]
        timings = [row.seconds * 1000 for row in selected]
        stats = {
            "cases": len(selected), "expected_releases": len(expected), "released": len(released),
            "output_coverage": _rate(len(released), len(selected)),
            "release_recall": _rate(len(correct_releases), len(expected)),
            "correct_rejection_rate": _rate(sum(not row.released for row in withheld), len(withheld)),
            "expected_qc_misses": sum(len(row.missing_expected_qc) for row in selected),
            "analysis_time_ms_median": float(np.median(timings)) if timings else None,
            "analysis_time_ms_p95": float(np.percentile(timings, 95)) if timings else None,
        }
        if method == "ESW":
            stats.update({
                "boundary_error_same_effective_threshold": _error_statistics(
                    row.effective_boundary_error_v for row in correct_releases if row.effective_boundary_error_v is not None),
                "boundary_error_at_design_threshold": _error_statistics(
                    row.nominal_boundary_error_v for row in correct_releases if row.nominal_boundary_error_v is not None),
                "expected_labeled_peaks": sum(row.expected_local_peaks for row in selected),
                "local_peak_classification_accuracy": _rate(sum(row.correctly_classified_local_peaks for row in selected),
                                                            sum(row.expected_local_peaks for row in selected)),
            })
        else:
            correct = [row for row in selected if row.candidate_correct]
            wrong = sum(row.official_assignment_correct is False for row in released)
            stats.update({
                "candidate_assignment_recall": _rate(len(correct), sum(row.candidate_expected for row in selected)),
                "candidate_assignment_accuracy": _rate(len(correct), sum(row.candidate_present for row in selected)),
                "official_assignment_accuracy": _rate(len(released) - wrong, len(released)),
                "incorrect_assignment_rate": _rate(wrong, len(released)),
                "peak_error_for_matched_candidates": _error_statistics(error for row in correct for error in row.peak_errors_v),
                "midpoint_error_for_matched_candidates": _error_statistics(
                    row.midpoint_error_v for row in correct if row.midpoint_error_v is not None),
                "midpoint_error_for_issued_references": _error_statistics(
                    row.official_midpoint_error_v for row in correct if row.official_midpoint_error_v is not None),
            })
        summary[method] = stats
    return summary


def benchmark_payload(measurements: tuple[CaseMeasurement, ...], failures: tuple[CaseFailure, ...]) -> dict:
    return {"synthetic": True, "summary": summarize(measurements), "cases": [asdict(row) for row in measurements],
            "failures": [asdict(item) for item in failures]}
