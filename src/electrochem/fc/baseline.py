"""Fit local pre-peak baselines and compare bounded return-scan decay models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from electrochem.core import detect_peaks, fit_robust_line, mad_sigma
from electrochem.core.signal import LineFit, PeakFeature

from .config import FcConfig
from .models import BaselineFit, FcCurve


@dataclass(frozen=True, slots=True)
class LocalBaselines:
    selected: BaselineFit | None
    models: tuple[BaselineFit, ...]


def _transform(name: str, times: np.ndarray, scale: float) -> np.ndarray:
    if name == "cottrell":
        return 1 / np.sqrt(times + scale)
    return np.exp(-times / scale)


def evaluate_baseline(model: BaselineFit, curve: FcCurve) -> np.ndarray:
    if model.method == "linear":
        independent = curve.potential_v
    else:
        independent = _transform(model.method, curve.elapsed_from_switch_s, model.time_parameter_s)
    return model.intercept_ma + model.coefficient * independent


def _validated_fit(
    name: str, independent: np.ndarray, current: np.ndarray, solve: LineFit, x: np.ndarray, times: np.ndarray | None,
    peak_x: float, scale: float | None, curve: FcCurve, config: FcConfig,
) -> BaselineFit:
    n = x.size
    boundary = n - max(2, n // 5)
    validation_rmse = None
    if boundary >= 3 and np.ptp(independent[:boundary]) > 0:
        trained = fit_robust_line(independent[:boundary], current[:boundary], config.common.signal)
        prediction = trained.intercept + trained.slope * independent[boundary:]
        validation_rmse = float(np.sqrt(np.mean((prediction - current[boundary:])**2)))
    return BaselineFit(
        name, (float(x[0]), float(x[-1])), None if times is None else (float(times[0]), float(times[-1])),
        curve.time_basis if name != "linear" else None, solve.intercept, solve.slope, scale,
        n, solve.rmse, solve.noise_sigma, solve.r_squared, abs(peak_x - x[-1]), validation_rmse,
    )


def _fit_decay(name: str, x: np.ndarray, t: np.ndarray, current: np.ndarray, peak_x: float,
               curve: FcCurve, config: FcConfig) -> BaselineFit | None:
    scales = np.geomspace(config.baseline_decay_time_min_s, config.baseline_decay_time_max_s,
                          config.baseline_decay_grid_points)
    chosen = None
    for scale in scales:
        transformed = _transform(name, t, scale)
        width = float(np.ptp(transformed))
        if not np.all(np.isfinite(transformed)) or width <= np.finfo(float).eps * np.max(np.abs(transformed)):
            continue
        # Compare the bounded grid quickly; use a robust fit once on the selected scale.
        design = np.column_stack((np.ones(t.size), (transformed - np.mean(transformed)) / width))
        residuals = current - design @ np.linalg.lstsq(design, current, rcond=None)[0]
        error = float(np.mean(residuals**2))
        if chosen is None or error < chosen[0]:
            chosen = error, float(scale), transformed
    if chosen is None:
        return None
    _, scale, independent = chosen
    fit = fit_robust_line(independent, current, config.common.signal)
    return _validated_fit(name, independent, current, fit, x, t, peak_x, scale, curve, config)


def _acceptable(
    model: BaselineFit, curve: FcCurve, observed: np.ndarray, peak: PeakFeature, config: FcConfig,
) -> bool:
    predicted = evaluate_baseline(model, curve)
    residual = curve.current_ma[observed] - predicted[observed]
    # Broad residual peaks in the candidate background indicate contamination.
    amplitude = max(peak.prominence, config.minimum_peak_prominence_ma)
    observed_noise = mad_sigma(np.diff(residual)) / np.sqrt(2)
    prominence = max(amplitude * config.baseline_residual_prominence_fraction,
                     config.minimum_peak_snr * min(observed_noise, model.noise_sigma_ma))
    if any(detect_peaks(curve.potential_v[observed], residual, sign=sign, minimum_prominence=prominence,
                        minimum_width_v=config.minimum_peak_width_v) for sign in (-1, 1)):
        return False
    if model.blocked_validation_rmse_ma is not None:
        block_limit = max(amplitude * config.baseline_height_sensitivity_fraction,
                          config.minimum_peak_snr * observed_noise, config.minimum_noise_sigma_ma)
        if model.blocked_validation_rmse_ma > block_limit:
            return False
    extrapolation_change = abs(predicted[peak.sample_index] - predicted[observed[-1]])
    return bool(extrapolation_change <= config.baseline_maximum_projection_multiple * amplitude)


def fit_baselines(curve: FcCurve, peak: PeakFeature, previous_boundary_x: float | None, config: FcConfig) -> LocalBaselines:
    """Use acquisition-order pre-peak points and keep viable model alternatives."""
    direction = curve.direction.sign
    x = direction * curve.potential_v
    center = x[peak.sample_index]
    half = max(0.0, center - direction * peak.left_width_potential_v)
    for factor in config.baseline_shoulder_factors:
        end = center - max(config.baseline_minimum_peak_gap_v, factor * half)
        start = end - config.baseline_window_v
        if previous_boundary_x is not None:
            start = max(start, previous_boundary_x)
        observed = np.flatnonzero((x >= start) & (x <= end) & ~curve.interpolated)
        if observed.size < config.baseline_minimum_points:
            continue
        if (x[observed[-1]] - x[observed[0]] < config.baseline_minimum_width_v
                or center - x[observed[-1]] > config.baseline_maximum_extrapolation_v):
            continue
        potential = curve.potential_v[observed]
        measured = curve.current_ma[observed]
        times = None if curve.elapsed_from_switch_s is None else curve.elapsed_from_switch_s[observed]
        line = fit_robust_line(potential, measured, config.common.signal)
        linear = _validated_fit("linear", potential, measured, line, potential, times, peak.potential_v, None, curve, config)
        models = [linear]
        if times is not None and curve.direction.sign == -1:
            for name in ("cottrell", "exponential"):
                fit = _fit_decay(name, potential, times, measured, peak.potential_v, curve, config)
                if fit is not None:
                    models.append(fit)
        accepted = [model for model in models if _acceptable(model, curve, observed, peak, config)]
        if not accepted:
            continue
        preferred = accepted
        if linear in accepted:
            gain = max(linear.rmse_ma * config.baseline_decay_minimum_gain, config.minimum_noise_sigma_ma)
            preferred = [
                model for model in accepted if model is linear or (
                    linear.rmse_ma - model.rmse_ma > gain
                    and (model.blocked_validation_rmse_ma is None or linear.blocked_validation_rmse_ma is None
                         or model.blocked_validation_rmse_ma <= linear.blocked_validation_rmse_ma + config.minimum_noise_sigma_ma)
                )
            ]
        best = min(preferred, key=lambda fit: fit.rmse_ma)
        return LocalBaselines(best, tuple(accepted))
    return LocalBaselines(None, ())
