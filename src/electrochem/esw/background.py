"""Select a quiet, measured subinterval and estimate capacitive background."""

from __future__ import annotations

import numpy as np

from electrochem.core import detect_peaks, fit_robust_line, mad_sigma
from electrochem.core.models import FloatArray

from .config import ESWConfig
from .models import BaselineCandidate, ESWSegment


def _shape_deviation(x: FloatArray, residual: FloatArray, count: int) -> float | None:
    edges = np.linspace(x[0], x[-1], count + 1)
    indexes = np.searchsorted(x, edges)
    indexes[-1] = x.size
    medians = [float(np.median(residual[start:end])) for start, end in zip(indexes[:-1], indexes[1:]) if end > start]
    if len(medians) < (count + 1) // 2:
        return None
    return max(abs(value) for value in medians)


def _fit_candidate(
    segment: ESWSegment,
    mask: np.ndarray,
    basis: str,
    absolute_threshold: float,
    config: ESWConfig,
) -> BaselineCandidate | None:
    indices = np.flatnonzero(mask & ~segment.interpolated)
    if indices.size < config.baseline_minimum_points:
        return None
    x = segment.normalized_potential_v[indices]
    if x[-1] - x[0] < config.baseline_minimum_width_v:
        return None
    current = segment.current_signal[indices]
    fit = fit_robust_line(x, current, config.common.signal)
    # The differenced estimate keeps broad structured drift from inflating the
    # acceptance limit. Report the original residual MAD for thresholding.
    adjacent = np.diff(indices) == 1
    high_frequency_noise = mad_sigma(np.diff(fit.residuals)[adjacent])
    noise_guard = fit.noise_sigma
    if high_frequency_noise is not None:
        noise_guard = min(noise_guard, high_frequency_noise / np.sqrt(2.0))
    shape_limit = max(
        config.baseline_residual_threshold_fraction * absolute_threshold,
        config.baseline_structure_noise_multiplier * noise_guard,
    )
    shape = _shape_deviation(x, fit.residuals, config.baseline_shape_bins)
    reasons = []
    # A near-zero model can miss relative IRLS convergence below any meaningful
    # experimental scale. Retain that diagnostic and accept only a tiny RMSE.
    if not fit.converged and fit.rmse > config.baseline_convergence_rmse_fraction * absolute_threshold:
        reasons.append("BASELINE_FIT_NOT_CONVERGED")
    if shape is None:
        reasons.append("BASELINE_SPARSE_POTENTIAL_COVERAGE")
    elif shape > shape_limit:
        reasons.append("BASELINE_STRUCTURED_RESIDUAL")
    prominence = max(config.baseline_peak_threshold_fraction * absolute_threshold,
                     config.baseline_peak_noise_multiplier * noise_guard)
    # A sharp sampled outlier will not satisfy the physical peak width test.
    for sign in (1, -1):
        if detect_peaks(x, fit.residuals, sign=sign, minimum_prominence=prominence,
                        minimum_width_v=config.peak_minimum_width_v):
            reasons.append("BASELINE_REACTION_OR_DRIFT")
            break
    potential = segment.potential_v[indices]
    return BaselineCandidate(
        basis, (float(potential[0]), float(potential[-1])), indices.size, fit.slope, fit.intercept,
        fit.noise_sigma, shape, tuple(reasons), fit.r_squared, fit.rmse, fit.converged,
    )


def select_background(
    segments: tuple[ESWSegment, ...],
    span_v: float,
    ocp_x: float | None,
    absolute_threshold: float,
    config: ESWConfig,
) -> tuple[BaselineCandidate | None, tuple[BaselineCandidate, ...]]:
    """Try the initial prefix, then subintervals supported by the OCP window."""
    candidates = []
    for segment in segments:
        x = segment.normalized_potential_v
        windows = []
        if x[0] == 0:
            end = min(float(x[-1]), span_v * config.baseline_initial_fraction)
            windows.extend(("initial", 0.0, end * fraction) for fraction in config.baseline_window_fractions)
        if ocp_x is not None:
            lower = max(float(x[0]), ocp_x - config.baseline_ocp_window_v)
            upper = min(float(x[-1]), ocp_x + config.baseline_ocp_window_v)
            if upper - lower >= config.baseline_minimum_width_v:
                for fraction in config.baseline_window_fractions:
                    width = (upper - lower) * fraction
                    windows.append(("ocp", lower, lower + width))
                    if fraction < 1:
                        windows.append(("ocp", upper - width, upper))
        for basis, lower, upper in windows:
            mask = (x >= lower) & (x <= upper)
            candidate = _fit_candidate(segment, mask, basis, absolute_threshold, config)
            if candidate is not None and candidate not in candidates:
                candidates.append(candidate)
    if not candidates:
        return None, ()
    selected = min(
        candidates,
        key=lambda item: (
            not item.accepted,
            item.basis != "initial",
            -abs(item.potential_range_v[1] - item.potential_range_v[0]),
        ),
    )
    return selected, tuple(candidates)
