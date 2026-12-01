"""Signal transforms using physical potential widths and original sample coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import find_peaks, peak_widths, savgol_filter

from .config import SignalConfig
from .models import FloatArray, IndexArray, QCFlag, readonly_array


@dataclass(frozen=True, slots=True, eq=False)
class SignalResult:
    smooth: FloatArray
    first_derivative: FloatArray
    second_derivative: FloatArray
    support_points: IndexArray
    edge_fit: np.ndarray
    method: str
    effective_window_v: float
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True, eq=False)
class LineFit:
    slope: float
    intercept: float
    predicted: FloatArray
    residuals: FloatArray
    noise_sigma: float
    rmse: float
    r_squared: float | None
    converged: bool
    n_points: int


@dataclass(frozen=True, slots=True)
class PeakFeature:
    sample_index: int
    potential_v: float
    signal_value: float
    prominence: float
    width_v: float
    left_width_potential_v: float
    right_width_potential_v: float


@dataclass(frozen=True, slots=True)
class PeakFit:
    sample_index: int
    discrete_potential_v: float
    potential_v: float | None
    signal_value: float | None
    interval_v: tuple[float, float] | None
    n_points: int
    rmse: float | None
    curvature_per_v2: float | None
    resolution_v: float | None
    numerical_standard_error_v: float | None
    qc_flags: tuple[QCFlag, ...]


def _aligned(potential_v: ArrayLike, values: ArrayLike) -> tuple[FloatArray, FloatArray]:
    potential = np.asarray(potential_v, dtype=np.float64)
    signal = np.asarray(values, dtype=np.float64)
    if potential.ndim != 1 or signal.shape != potential.shape or not potential.size:
        raise ValueError("Potential and signal must be nonempty, aligned one-dimensional arrays")
    if not np.all(np.isfinite(potential)) or not np.all(np.isfinite(signal)):
        raise ValueError("Only continuous, finite intervals support signal fitting")
    return potential, signal


def _orientation(potential: FloatArray) -> int:
    steps = np.diff(potential)
    if np.all(steps > 0):
        return 1
    if np.all(steps < 0):
        return -1
    raise ValueError("Potential must be strictly monotonic within the supplied interval")


def _local_transforms(
    x: FloatArray, y: FloatArray, window: float, order: int,
) -> tuple[FloatArray, FloatArray, FloatArray, IndexArray, np.ndarray]:
    outputs = np.full((3, x.size), np.nan)
    support = np.zeros(x.size, dtype=np.int64)
    half = window / 2
    edge = (x - half < x[0]) | (x + half > x[-1])
    lower = np.clip(x - half, x[0], max(x[0], x[-1] - window))
    upper = np.minimum(lower + window, x[-1])
    left = np.searchsorted(x, np.nextafter(lower, -np.inf))
    right = np.searchsorted(x, np.nextafter(upper, np.inf), side="right")
    for index, (first, stop) in enumerate(zip(left, right)):
        support[index] = stop - first
        if stop - first <= order:
            continue
        local = x[first:stop] - x[index]
        scale = float(np.max(np.abs(local)))
        design = np.polynomial.polynomial.polyvander(local / scale, order)
        coef, _, rank, _ = np.linalg.lstsq(design, y[first:stop], rcond=None)
        if rank == order + 1:
            outputs[:, index] = coef[0], coef[1] / scale, 2 * coef[2] / scale**2
    return outputs[0], outputs[1], outputs[2], support, edge


def smooth_and_differentiate(
    potential_v: ArrayLike, values: ArrayLike, config: SignalConfig | None = None,
) -> SignalResult:
    """Smooth and compute both derivatives with respect to physical potential (V)."""
    config = SignalConfig() if config is None else config
    potential, y = _aligned(potential_v, values)
    sign = _orientation(potential)
    x = sign * potential
    spacing = np.diff(x)
    nominal = float(np.median(spacing)) if spacing.size else 0.0
    uniform = nominal > 0 and np.all(np.abs(spacing - nominal) <= nominal * config.uniform_spacing_rtol)
    window = config.sg_window_v
    method = "local_polynomial"
    half_points = floor(window / (2 * nominal) + config.uniform_spacing_rtol) if uniform else 0
    count = min(2 * half_points + 1, x.size if x.size % 2 else x.size - 1)
    if uniform and count > config.sg_polyorder:
        smooth, first, second = (
            savgol_filter(y, count, config.sg_polyorder, deriv=order, delta=nominal, mode="interp")
            for order in range(3)
        )
        support = np.full(x.size, count, dtype=np.int64)
        edge = (np.arange(x.size) < count // 2) | (np.arange(x.size) >= x.size - count // 2)
        effective_window = nominal * (count - 1)
        method = "savitzky_golay"
    else:
        smooth, first, second, support, edge = _local_transforms(x, y, window, config.sg_polyorder)
        effective_window = min(window, float(x[-1] - x[0]))
    flags = ()
    if np.any(~np.isfinite(smooth)):
        flags = (QCFlag("FILTER_INSUFFICIENT_SUPPORT", "The physical filter window lacks adequate sample support"),)
    return SignalResult(
        readonly_array(smooth), readonly_array(sign * first), readonly_array(second),
        readonly_array(support, np.int64), readonly_array(edge, np.bool_), method, effective_window, flags,
    )


def mad_sigma(residuals: ArrayLike) -> float | None:
    """Gaussian-equivalent MAD from finite residuals."""
    values = np.asarray(residuals, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def fit_robust_line(
    potential_v: ArrayLike, values: ArrayLike, config: SignalConfig | None = None,
) -> LineFit:
    """Fit only the caller's candidate quiet interval using Huber IRLS."""
    config = SignalConfig() if config is None else config
    x, y = _aligned(potential_v, values)
    center = float(np.mean(x))
    scale = float(np.ptp(x))
    if x.size < 3 or scale == 0:
        raise ValueError("Background fitting needs at least three observations with a nonzero potential span")
    design = np.column_stack((np.ones(x.size), (x - center) / scale))
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    floor_scale = np.finfo(float).eps * max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    converged = False
    for _ in range(config.robust_max_iterations):
        residuals = y - design @ coef
        absolute = np.abs(residuals)
        sigma = max(float(mad_sigma(residuals)), floor_scale)
        limit = config.robust_huber_c * sigma
        weights = np.ones_like(y)
        outlier = absolute > limit
        weights[outlier] = np.sqrt(limit / absolute[outlier])
        updated = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)[0]
        if np.linalg.norm(updated - coef) <= config.robust_tolerance * max(np.linalg.norm(updated), floor_scale):
            converged = True
            coef = updated
            break
        coef = updated
    predicted = design @ coef
    residuals = y - predicted
    slope = float(coef[1] / scale)
    variance_sum = float(np.sum((y - np.mean(y)) ** 2))
    sse = float(np.sum(residuals**2))
    return LineFit(
        slope, float(coef[0] - slope * center), readonly_array(predicted), readonly_array(residuals),
        float(mad_sigma(residuals)), float(np.sqrt(sse / x.size)),
        1 - sse / variance_sum if variance_sum > 0 else None, converged, x.size,
    )


def detect_peaks(
    potential_v: ArrayLike,
    values: ArrayLike,
    *,
    sign: int = 1,
    minimum_prominence: float,
    minimum_width_v: float,
) -> tuple[PeakFeature, ...]:
    """Detect extrema and measure half-prominence widths on the actual potential axis."""
    x, y = _aligned(potential_v, values)
    _orientation(x)
    if sign not in (-1, 1):
        raise ValueError("Peak sign must be +1 or -1")
    if not all(isfinite(value) and value >= 0 for value in (minimum_prominence, minimum_width_v)):
        raise ValueError("Signal prominence and potential width minima must be finite and nonnegative")
    oriented = sign * y
    indices, props = find_peaks(oriented, prominence=minimum_prominence)
    if not indices.size:
        return ()
    _, _, left_ips, right_ips = peak_widths(
        oriented, indices, prominence_data=(props["prominences"], props["left_bases"], props["right_bases"])
    )
    sample_index = np.arange(x.size)
    left_v = np.interp(left_ips, sample_index, x)
    right_v = np.interp(right_ips, sample_index, x)
    widths = np.abs(right_v - left_v)
    return tuple(
        PeakFeature(int(index), float(x[index]), float(y[index]), float(prominence), float(width),
                    float(left), float(right))
        for index, prominence, width, left, right in zip(indices, props["prominences"], widths, left_v, right_v)
        if width >= minimum_width_v
    )


def refine_peak(
    potential_v: ArrayLike,
    baseline_corrected: ArrayLike,
    sample_index: int,
    config: SignalConfig | None = None,
    *,
    sign: int = 1,
) -> PeakFit:
    """Estimate a continuous extremum from the original near-top sample points."""
    config = SignalConfig() if config is None else config
    x, y = _aligned(potential_v, baseline_corrected)
    _orientation(x)
    if sign not in (-1, 1) or not 0 <= sample_index < x.size:
        raise ValueError("Peak sign or sample index is invalid")
    origin = float(x[sample_index])
    y = sign * y
    amplitude = float(y[sample_index])
    width = config.peak_fit_maximum_width_v
    above = (y >= config.peak_top_fraction * amplitude) & (np.abs(x - origin) <= width / 2)
    before = np.flatnonzero(~above[:sample_index])
    after = np.flatnonzero(~above[sample_index + 1 :])
    left = int(before[-1]) + 1 if before.size else 0
    right = sample_index + 1 + int(after[0]) if after.size else x.size
    count = right - left
    support = x[left:right]
    interval = (float(np.min(support)), float(np.max(support)))
    resolution = float(np.median(np.abs(np.diff(support)))) if count > 1 else None

    def failure(reason: str, rmse: float | None = None, curvature: float | None = None) -> PeakFit:
        flag = QCFlag("PEAK_REFINEMENT_FAILED", reason)
        return PeakFit(sample_index, origin, None, None, interval, count, rmse, curvature, resolution, None, (flag,))

    if amplitude <= 0 or count < config.peak_fit_minimum_points or not left < sample_index < right - 1:
        return failure("The candidate lacks positive, two-sided near-top sample support")

    scale = max(abs(interval[0] - origin), abs(interval[1] - origin))
    coordinate = (support - origin) / scale
    design = np.polynomial.polynomial.polyvander(coordinate, 2)
    weights = np.exp(-0.5 * coordinate**2)
    weighted_design = design * np.sqrt(weights[:, None])
    coef, _, rank, _ = np.linalg.lstsq(weighted_design, y[left:right] * np.sqrt(weights), rcond=None)
    residual = y[left:right] - design @ coef
    rmse = float(np.sqrt(np.mean(residual**2)))
    c, b, a = coef
    curvature = float(sign * 2 * a / scale**2)
    if rank != 3 or a >= 0:
        return failure("Near-top fit has an incompatible curvature or lacks rank", rmse, curvature)
    vertex = -b / (2 * a)
    position = float(origin + vertex * scale)
    if not interval[0] < position < interval[1] or abs(position - origin) > config.peak_fit_maximum_shift_v:
        return failure("The fitted extremum falls outside candidate peak support", rmse, curvature)
    if rmse > amplitude * config.peak_fit_maximum_relative_rmse:
        return failure("Peak fit residual exceeds the configured fraction of peak height", rmse, curvature)
    standard_error = None
    if count > 3:
        # Local numerical precision under the fit model. This excludes systematic errors.
        gradient = np.array([0.0, -0.5 / a, 0.5 * b / a**2]) * scale
        inverse_design = np.linalg.pinv(weighted_design)
        variance = np.sum(weights * residual**2) / (count - 3)
        standard_error = float(np.sqrt(variance) * np.linalg.norm(gradient @ inverse_design))
    height = float(sign * (c + b * vertex + a * vertex**2))
    return PeakFit(sample_index, origin, position, height, interval, count, rmse, curvature, resolution, standard_error, ())
