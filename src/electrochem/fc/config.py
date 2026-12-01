"""Configuration for exploratory and qualified Fc peak-pair assessment."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Literal

import yaml

from electrochem.core import CommonConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class FcConfig:
    common: CommonConfig = field(default_factory=CommonConfig)
    primary_trace_id: str | None = None
    cycle_index: int | None = None
    cycle_selection: Literal["prefer_second", "best_supported"] = "prefer_second"
    default_temperature_k: float = 298.15
    maximum_pair_separation_v: float = 0.40
    maximum_ir_extended_pair_separation_v: float = 0.65
    delta_ep_preferred_low_v: float = 0.055
    delta_ep_preferred_high_v: float = 0.120
    delta_ep_warning_low_v: float = 0.045
    delta_ep_warning_high_v: float = 0.250
    current_ratio_preferred_low: float = 0.85
    current_ratio_preferred_high: float = 1.15
    instability_ratio_threshold: float = 0.70
    maximum_reference_current_ratio: float = 1.50
    midpoint_stability_target_v: float = 0.005
    maximum_midpoint_ir_shift_v: float = 0.020
    prior_sigma_v: float = 0.080

    minimum_peak_prominence_ma: float = 0.005
    minimum_peak_width_v: float = 0.008
    detrended_peak_window_v: float = 0.180
    detrended_peak_prominence_multiplier: float = 1.50
    minimum_peak_snr: float = 5.0
    preferred_peak_snr: float = 12.0
    minimum_noise_sigma_ma: float = 0.00005
    peak_top_fraction: float = 0.90
    peak_fit_window_factors: tuple[float, ...] = (0.75, 1.25)
    peak_fit_maximum_sensitivity_v: float = 0.002
    peak_match_tolerance_v: float = 0.025
    peak_merge_tolerance_v: float = 0.015
    peak_overlap_width_fraction: float = 0.60
    half_peak_width_relative_tolerance: float = 0.35
    cycle_peak_match_tolerance_v: float = 0.030
    cycle_current_change_fraction: float = 0.20
    cycle_background_change_ma: float = 0.025

    baseline_window_v: float = 0.100
    baseline_minimum_width_v: float = 0.025
    baseline_minimum_points: int = 9
    baseline_minimum_peak_gap_v: float = 0.025
    baseline_maximum_extrapolation_v: float = 0.160
    baseline_shoulder_factors: tuple[float, ...] = (3.0, 2.5, 2.0, 1.5)
    baseline_residual_prominence_fraction: float = 0.10
    baseline_decay_time_min_s: float = 0.03
    baseline_decay_time_max_s: float = 30.0
    baseline_decay_grid_points: int = 15
    baseline_decay_minimum_gain: float = 0.20
    baseline_competing_rmse_fraction: float = 0.25
    baseline_height_sensitivity_fraction: float = 0.18
    baseline_position_sensitivity_v: float = 0.004
    baseline_maximum_projection_multiple: float = 2.5
    nicholson_minimum_vertex_overrun_v: float = 0.10
    nicholson_minimum_switch_current_ratio: float = 0.05

    blank_scan_rate_tolerance: float = 0.05
    blank_area_tolerance: float = 0.05
    blank_temperature_tolerance_k: float = 2.0
    blank_dilution_tolerance: float = 0.01
    blank_ru_relative_tolerance: float = 0.25
    blank_ru_absolute_tolerance_ohm: float = 5.0
    blank_minimum_points: int = 15
    blank_minimum_common_width_v: float = 0.10
    blank_maximum_reference_shift_v: float = 0.030
    blank_maximum_reference_uncertainty_v: float = 0.005
    blank_switch_potential_tolerance_v: float = 0.050
    blank_artifact_match_v: float = 0.12
    blank_artifact_balance_fraction: float = 0.30
    blank_artifact_excursion_fraction: float = 0.12
    blank_background_shift_ma: float = 0.025
    blank_other_peak_relative_prominence: float = 0.45
    blank_matched_peak_relative_prominence: float = 0.50

    default_fc_concentration_mm: float = 1.0
    additional_fc_concentration_mm: float = 0.5
    peak_pair_ambiguity_margin: float = 0.12
    identity_pass_score: float = 0.80
    reference_quality_pass_score: float = 0.70
    identity_level0_cap: float = 0.65
    identity_level1_cap: float = 0.88
    quality_unmeasured_stability_cap: float = 0.85
    minimum_identity_coverage: float = 0.45
    minimum_reference_quality_coverage: float = 0.55
    identity_weights: tuple[float, ...] = (.35, .30, .15, .10, .05, .05)
    reference_quality_weights: tuple[float, ...] = (.20, .20, .25, .15, .10, .10)

    identity_level2_cap: float = 0.95
    identity_level3_cap: float = 1.0
    minimum_concentration_coverage: float = 0.50
    minimum_concentration_levels: int = 3
    minimum_nonzero_concentration_levels: int = 2
    minimum_concentration_span_mm: float = 0.50
    concentration_minimum_r_squared: float = 0.90
    concentration_maximum_residual_fraction: float = 0.15
    concentration_peak_stability_v: float = 0.020
    concentration_minimum_response_ma: float = 0.008
    concentration_maximum_shape_change_fraction: float = 0.35

    minimum_scan_rates: int = 3
    minimum_scan_rate_span_ratio: float = 4.0
    scan_rate_minimum_loo_gain_fraction: float = 0.15
    scan_rate_minimum_model_difference_ma: float = 0.0005
    scan_rate_exponent_confidence_fraction: float = 0.95
    scan_rate_diffusion_target: float = 0.50
    scan_rate_surface_target: float = 1.0
    scan_rate_exponent_tolerance: float = 0.20
    replicate_minimum_count: int = 2
    level_match_relative_tolerance: float = 0.001
    swv_peak_match_tolerance_v: float = 0.025
    swv_peak_competition_tolerance_v: float = 0.040
    swv_baseline_edge_fraction: float = 0.10
    swv_minimum_prominence_ma_cm2: float = 0.005
    uncertainty_filter_factors: tuple[float, ...] = (.75, 1.25)
    numerical_uncertainty_warning_v: float = 0.005

    def __post_init__(self) -> None:
        if not isinstance(self.common, CommonConfig):
            raise ValueError("common must be a CommonConfig")
        if self.cycle_selection not in ("prefer_second", "best_supported"):
            raise ValueError("cycle_selection must be prefer_second or best_supported")
        if self.primary_trace_id is not None and (not isinstance(self.primary_trace_id, str) or not self.primary_trace_id.strip()):
            raise ValueError("primary_trace_id must be a nonempty string")
        integers = {
            "baseline_minimum_points": 3, "baseline_decay_grid_points": 3, "blank_minimum_points": 3,
            "minimum_concentration_levels": 3, "minimum_nonzero_concentration_levels": 2,
            "minimum_scan_rates": 3, "replicate_minimum_count": 2,
        }
        if self.cycle_index is not None:
            integers["cycle_index"] = 1
        for name, lower in integers.items():
            number = getattr(self, name)
            if type(number) is not int or number < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        sequences = (
            "peak_fit_window_factors", "baseline_shoulder_factors", "identity_weights", "reference_quality_weights",
            "uncertainty_filter_factors",
        )
        for name in sequences:
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for item in fields(self):
            name = item.name
            value = getattr(self, name)
            if name in ("common", "primary_trace_id", "cycle_index", "cycle_selection") or name in integers:
                continue
            values = value if name in sequences else (value,)
            allow_zero = name.endswith("_weights")
            for number in values:
                if isinstance(number, bool) or not isfinite(number) or number < 0 or number == 0 and not allow_zero:
                    raise ValueError(f"{name} contains an invalid number")
                if ("fraction" in name or
                    name.endswith(("_cap", "_score", "_coverage"))) and number > 1:
                    raise ValueError(f"{name} must not exceed one")
        if not 0 < self.peak_top_fraction < 1 or not self.baseline_shoulder_factors:
            raise ValueError("The peak-top fraction and baseline shoulder factors must support a finite window")
        if not (self.delta_ep_warning_low_v < self.delta_ep_preferred_low_v < self.delta_ep_preferred_high_v
                < self.delta_ep_warning_high_v <= self.maximum_pair_separation_v <= self.maximum_ir_extended_pair_separation_v):
            raise ValueError("Peak separation bands must be ordered")
        if not self.instability_ratio_threshold < self.current_ratio_preferred_low < 1 < self.current_ratio_preferred_high < self.maximum_reference_current_ratio:
            raise ValueError("Current-ratio bands must be ordered")
        if not self.baseline_minimum_width_v <= self.baseline_window_v < self.baseline_maximum_extrapolation_v:
            raise ValueError("Baseline widths and extrapolation limit must be ordered")
        if self.baseline_decay_time_min_s >= self.baseline_decay_time_max_s:
            raise ValueError("Decay time limits must be ordered")
        if not self.identity_level0_cap < self.identity_pass_score <= self.identity_level1_cap:
            raise ValueError("The identity caps must allow levels 1 and higher to pass")
        if not self.identity_level1_cap <= self.identity_level2_cap <= self.identity_level3_cap:
            raise ValueError("Identity caps must increase with evidence level")
        if not 0 < self.scan_rate_exponent_confidence_fraction < 1 or self.minimum_scan_rate_span_ratio <= 1:
            raise ValueError("Scan-rate evidence needs a finite confidence level and nontrivial rate span")
        if self.scan_rate_diffusion_target >= self.scan_rate_surface_target:
            raise ValueError("Diffusion and surface exponent targets must be ordered")
        if self.swv_peak_match_tolerance_v > self.swv_peak_competition_tolerance_v:
            raise ValueError("The SWV competition window must contain the peak-match window")
        if self.swv_baseline_edge_fraction >= 0.5:
            raise ValueError("SWV background intervals may not meet in the middle of the sweep")
        if self.minimum_peak_snr >= self.preferred_peak_snr or self.peak_merge_tolerance_v > self.peak_match_tolerance_v:
            raise ValueError("Peak SNR and match tolerances must be ordered")
        for name in ("identity_weights", "reference_quality_weights"):
            weights = getattr(self, name)
            if len(weights) != 6 or abs(sum(weights) - 1) > 1e-9:
                raise ValueError(f"{name} must contain six weights summing to one")


def load_fc_config(path: str | Path, *, common: CommonConfig | None = None) -> FcConfig:
    """Load a partial Fc YAML override with explicit validation."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        values = yaml.safe_load(stream)
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError("Fc configuration must be a mapping")
    unknown = set(values) - {item.name for item in fields(FcConfig) if item.name != "common"}
    if unknown:
        raise ValueError(f"Unknown Fc options: {sorted(map(str, unknown))}")
    try:
        return FcConfig(common=CommonConfig() if common is None else common, **values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid Fc configuration: {error}") from error
