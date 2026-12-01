"""Configuration of operational ESW thresholds and interval rules."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path

import yaml

from electrochem.core import CommonConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class ESWConfig:
    common: CommonConfig = field(default_factory=CommonConfig)
    absolute_threshold_ma_cm2: float = 0.10
    absolute_threshold_ma: float = 0.10
    noise_multiplier: float = 6.0
    sensitivity_thresholds_ma_cm2: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20, 0.50)
    sensitivity_thresholds_ma: tuple[float, ...] = ()
    raw_threshold_ma_cm2: float | None = None
    raw_threshold_ma: float | None = None

    baseline_initial_fraction: float = 0.15
    baseline_ocp_window_v: float = 0.20
    baseline_minimum_width_v: float = 0.025
    baseline_minimum_points: int = 12
    baseline_window_fractions: tuple[float, ...] = (1.0, 0.5, 0.25)
    baseline_shape_bins: int = 6
    baseline_residual_threshold_fraction: float = 0.40
    baseline_structure_noise_multiplier: float = 2.5
    baseline_peak_threshold_fraction: float = 0.60
    baseline_peak_noise_multiplier: float = 6.0
    baseline_convergence_rmse_fraction: float = 0.001

    hysteresis_fraction: float = 0.70
    minimum_event_width_v: float = 0.030
    minimum_sustained_width_v: float = 0.050
    preferred_tail_width_v: float = 0.100
    above_threshold_fraction: float = 0.95
    maximum_gap_v: float = 0.010
    positive_slope_reference_fraction: float = 0.85
    minimum_measured_support_points: int = 4
    method_disagreement_v: float = 0.10

    peak_minimum_width_v: float = 0.008
    peak_prominence_threshold_fraction: float = 0.30
    peak_prominence_noise_multiplier: float = 4.0
    peak_recovery_observation_v: float = 0.050
    peak_recovery_current_fraction: float = 0.25
    peak_recovery_noise_multiplier: float = 3.0
    peak_recovery_minimum_fraction: float = 0.80
    passivation_minimum_decay_fraction: float = 0.50
    terminal_peak_minimum_drop_fraction: float = 0.20

    tangent_current_fraction_low: float = 0.20
    tangent_current_fraction_high: float = 0.80
    tangent_minimum_fit_width_v: float = 0.020
    tangent_preferred_fit_width_v: float = 0.050
    tangent_minimum_points: int = 7
    tangent_minimum_r_squared: float = 0.95
    tangent_maximum_relative_rmse: float = 0.08
    tangent_minimum_slope_snr: float = 3.0
    tangent_maximum_extrapolation_v: float = 0.10
    tangent_maximum_onset_delay_v: float = 0.025

    derivative_noise_multiplier: float = 5.0
    derivative_minimum_width_v: float = 0.012
    derivative_minimum_rise_fraction: float = 0.20
    derivative_search_before_v: float = 0.070
    derivative_search_after_v: float = 0.040

    exponential_minimum_width_v: float = 0.050
    exponential_minimum_points: int = 10
    exponential_noise_multiplier: float = 3.0
    exponential_minimum_log10_rise: float = 0.12
    exponential_minimum_r_squared: float = 0.80
    exponential_minimum_rmse_gain_fraction: float = 0.10

    overlap_lookahead_v: float = 0.120
    overlap_shoulder_window_v: float = 0.040
    overlap_minimum_slope_drop_fraction: float = 0.30
    overlap_minimum_curvature_snr: float = 4.0
    overlap_severe_shift_v: float = 0.035
    overlap_peak_width_multiplier: float = 2.0

    cycle_peak_match_tolerance_v: float = 0.050
    cycle_minimum_attenuation_fraction: float = 0.40
    comparison_scan_rate_fraction: float = 0.05
    comparison_area_fraction: float = 0.05
    comparison_temperature_tolerance_k: float = 2.0

    uncertainty_filter_factors: tuple[float, ...] = (0.75, 1.25)
    uncertainty_warning_v: float = 0.050
    boundary_score_weights: tuple[float, ...] = (0.15, 0.15, 0.25, 0.15, 0.15, 0.10, 0.05)
    censor_score_weights: tuple[float, ...] = (0.35, 0.30, 0.20, 0.15)
    quality_signal_to_noise_target: float = 10.0
    quality_partial_support_score: float = 0.65
    quality_review_cap: float = 0.79
    quality_severe_cap: float = 0.59
    pass_score: float = 0.80
    review_score: float = 0.60

    def __post_init__(self) -> None:
        minimum_integers = {
            "baseline_minimum_points": 3, "baseline_shape_bins": 4, "minimum_measured_support_points": 2,
            "tangent_minimum_points": 3, "exponential_minimum_points": 3,
        }
        for name, minimum in minimum_integers.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        tuple_options = (
            "sensitivity_thresholds_ma_cm2", "sensitivity_thresholds_ma", "baseline_window_fractions",
            "uncertainty_filter_factors", "boundary_score_weights", "censor_score_weights",
        )
        for name in tuple_options:
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for option in fields(self):
            name = option.name
            value = getattr(self, name)
            if name == "common" or name in minimum_integers or value is None and name.startswith("raw_threshold_"):
                continue
            values = value if name in tuple_options else (value,)
            allow_zero = name.endswith("_score_weights")
            for number in values:
                if isinstance(number, bool) or not isfinite(number) or number < 0 or number == 0 and not allow_zero:
                    scale = "nonnegative" if allow_zero else "positive"
                    raise ValueError(f"{name} must contain finite {scale} values")
                if ("fraction" in name or name.endswith(("_r_squared", "_score", "_cap"))) and number > 1:
                    raise ValueError(f"{name} must not exceed one")
        if not self.baseline_window_fractions:
            raise ValueError("baseline_window_fractions must contain at least one fraction")
        if self.hysteresis_fraction >= 1:
            raise ValueError("hysteresis_fraction must be less than one")
        if not self.minimum_event_width_v <= self.minimum_sustained_width_v <= self.preferred_tail_width_v:
            raise ValueError("Require event width <= sustained width <= preferred tail width")
        if self.maximum_gap_v >= self.minimum_sustained_width_v:
            raise ValueError("maximum_gap_v must be shorter than a sustained region")
        if self.tangent_current_fraction_low >= self.tangent_current_fraction_high:
            raise ValueError("Tangent current fraction bounds must increase")
        if self.tangent_minimum_fit_width_v > self.tangent_preferred_fit_width_v:
            raise ValueError("Tangent minimum width cannot exceed the preferred width")
        if not self.quality_severe_cap < self.review_score <= self.quality_review_cap < self.pass_score:
            raise ValueError("Quality caps and grade thresholds are not ordered")
        for name, weights, length in (("boundary_score_weights", self.boundary_score_weights, 7),
                                      ("censor_score_weights", self.censor_score_weights, 4)):
            if len(weights) != length or abs(sum(weights) - 1) > 1e-9:
                raise ValueError(f"{name} must contain {length} weights summing to one")


def load_esw_config(path: str | Path, *, common: CommonConfig | None = None) -> ESWConfig:
    """Read a partial ESW YAML override. The common config can be provided separately."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        overrides = yaml.safe_load(stream)
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("ESW configuration must be a mapping")
    unknown = set(overrides) - {item.name for item in fields(ESWConfig) if item.name != "common"}
    if unknown:
        raise ValueError(f"Unknown ESW options: {sorted(map(str, unknown))}")
    try:
        return ESWConfig(common=CommonConfig() if common is None else common, **overrides)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid ESW configuration: {error}") from error
